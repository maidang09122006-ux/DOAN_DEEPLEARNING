"""Unit test P0-B (docs/spec_p0b_instrumentation.md §8). Chỉ CPU, không tải gì từ mạng.

Chạy:  python -I -X utf8 tests/test_p0b.py        (hoặc: python -I -X utf8 -m pytest tests/test_p0b.py -q)
"""
import copy
import glob
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import train as T  # noqa: E402
from slu.crf import CRF  # noqa: E402
from slu.data import Labels  # noqa: E402
from slu.instrument import Monitor, crf_stats, env_info  # noqa: E402
from slu.models.bilstm import BiLSTMJoint  # noqa: E402
from slu.optim import GROUPS, build_optimizer, group_of, lr_by_group, lr_columns, param_groups  # noqa: E402


# ---------------------------------------------------------------- dữ liệu + mô hình tí hon
def fake_rows(n=24, seed=0):
    r = random.Random(seed)
    verbs = [("bật", "bật"), ("tắt", "tắt"), ("mở", "mở")]
    devs, rooms = ["đèn", "quạt", "cửa", "tivi"], [["phòng", "khách"], ["nhà", "bếp"], ["sân"]]
    rows = []
    for _ in range(n):
        v, it = r.choice(verbs)
        d, room = r.choice(devs), r.choice(rooms)
        toks = [v, d] + room + (["giúp", "tôi"] if r.random() < 0.5 else [])
        tags = ["O", "B-device", "B-room"] + ["I-room"] * (len(room) - 1) + ["O"] * (len(toks) - 2 - len(room))
        rows.append({"tokens": toks, "tags": tags, "intent": it})
    return rows


ROWS = fake_rows()
LABELS = Labels(ROWS)


def tiny_b1(char=False, seed=0):
    torch.manual_seed(seed)
    cfg = {"model": {"type": "bilstm", "emb_dim": 16, "hidden": 8, "layers": 2, "dropout": 0.3, "char_cnn": char,
                     "word_dropout": 0.1, "char_dim": 8, "char_filters": 8},
           "train": {"lr": 1e-3, "epochs": 2, "batch_size": 4}}
    return cfg, BiLSTMJoint(cfg, LABELS, ROWS)


class TinyTf(nn.Module):
    """Cùng tên thuộc tính với TransformerJoint (enc, drop, intent_head, slot_head, crf); RoBERTa 2 lớp d = 16,
    khởi tạo ngẫu nhiên từ config (không tải trọng số)."""

    def __init__(self, seed=0):
        super().__init__()
        from transformers import XLMRobertaConfig, XLMRobertaModel
        torch.manual_seed(seed)
        c = XLMRobertaConfig(vocab_size=60, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=40, type_vocab_size=1)
        self.enc = XLMRobertaModel(c)
        self.drop = nn.Dropout(0.1)
        self.intent_head = nn.Linear(16, 3)
        self.slot_head = nn.Linear(16, 5)
        self.crf = CRF(5)

    def forward(self, b):
        out = self.enc(input_ids=b["ids"], attention_mask=b["att"])
        return (self.intent_head(self.drop(out.pooler_output)), self.slot_head(self.drop(out.last_hidden_state)),
                b["mask"])


def tf_cfg(**tr):
    return {"model": {"type": "transformer"},
            "train": {"lr": 1e-3, "epochs": 4, "batch_size": 4, "warmup_steps": 0, "weight_decay": 0.0, **tr}}


def tf_batches(n=5, B=4, L=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        lens = torch.randint(3, L + 1, (B,), generator=g)
        lens[0] = L
        att = (torch.arange(L)[None, :] < lens[:, None]).long()
        ids = torch.randint(2, 60, (B, L), generator=g) * att + (1 - att)          # pad id 1
        out.append({"ids": ids, "att": att, "mask": att.bool(), "tags": torch.randint(0, 5, (B, L), generator=g) * att,
                    "intent": torch.randint(0, 3, (B,), generator=g)})
    return out


def b1_batches(model, bs=4):
    f = model.featurize(ROWS)
    return [model.collate(f[i:i + bs]) for i in range(0, len(f), bs)]


def train_steps(model, opt, sched, batches, n=20, c=0.5, seed=123):
    torch.manual_seed(seed)
    ce = nn.CrossEntropyLoss()
    model.train()
    for i in range(n):
        b = batches[i % len(batches)]
        il, em, mask = model(b)
        loss = c * ce(il, b["intent"]) + (1 - c) * model.crf.nll(em, b["tags"], mask)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched:
            sched.step()


def same_params(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def one_backward(model, b):
    model.train()
    il, em, mask = model(b)
    loss = 0.5 * nn.functional.cross_entropy(il, b["intent"]) + 0.5 * model.crf.nll(em, b["tags"], mask)
    model.zero_grad()
    loss.backward()


# ---------------------------------------------------------------- U1
def test_u1_each_param_in_exactly_one_group():
    for name, model in [("B1", tiny_b1()[1]), ("B1c", tiny_b1(char=True)[1]), ("RoBERTa", TinyTf())]:
        names = [n for n, _ in model.named_parameters()]
        groups = {n: group_of(n) for n in names}          # group_of báo lỗi nếu 0 hoặc ≥ 2 nhóm
        assert set(groups.values()) == set(GROUPS), (name, set(groups.values()))
        opt_groups = param_groups(model, {"lr": 1e-3}, transformer=(name == "RoBERTa"))
        ids = [id(p) for g in opt_groups for p in g["params"]]
        assert len(ids) == len(set(ids)) == len(names), name                 # đủ, không trùng
    for bad in ("foo.weight", "encoder.x"):
        try:
            group_of(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    tf = TinyTf()
    assert group_of("enc.pooler.dense.weight") == "encoder" and group_of("enc.embeddings.word_embeddings.weight") == "embedding"
    assert {n for n, _ in tf.named_parameters() if group_of(n) == "crf"} == {"crf.start", "crf.end", "crf.trans"}


# ---------------------------------------------------------------- U2
def test_u2_grouped_optimizer_bit_identical():
    # B1: Adam một nhóm (train.py cũ) vs build_optimizer (4 nhóm, cùng LR)
    cfg, base = tiny_b1()
    bt = b1_batches(base)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    oa = torch.optim.Adam(a.parameters(), lr=1e-3)
    ob, sb, _ = build_optimizer(cfg, b, len(bt))
    assert sb is None and len(ob.param_groups) == 4
    train_steps(a, oa, None, bt)
    train_steps(b, ob, None, bt)
    assert same_params(a, b), "B1 Adam"
    assert not same_params(a, base), "phải có cập nhật"
    c2 = copy.deepcopy(base)                            # đối chứng âm: đổi LR head thì phải khác
    oc, _, _ = build_optimizer({**cfg, "train": {**cfg["train"], "head_lr": 2e-3}}, c2, len(bt))
    train_steps(c2, oc, None, bt)
    assert not same_params(a, c2), "head_lr không có tác dụng"
    # Transformer: AdamW + lịch tuyến tính (train.py cũ) vs build_optimizer
    from transformers import get_linear_schedule_with_warmup
    base = TinyTf()
    bt = tf_batches()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    oa = torch.optim.AdamW(a.parameters(), lr=1e-3, eps=1e-8, weight_decay=0.0)
    sa = get_linear_schedule_with_warmup(oa, 3, 4 * len(bt))
    ob, sbb, _ = build_optimizer(tf_cfg(warmup_steps=3), b, len(bt))
    train_steps(a, oa, sa, bt, c=0.45)
    train_steps(b, ob, sbb, bt, c=0.45)
    assert same_params(a, b), "AdamW + schedule"
    # foreach (mặc định trên GPU) và single-tensor (mặc định trên CPU), cho cả Adam và AdamW
    for Opt in (torch.optim.Adam, torch.optim.AdamW):
        for fe in (False, True):
            a, b = copy.deepcopy(base), copy.deepcopy(base)
            oa = Opt(a.parameters(), lr=1e-3, weight_decay=0.0, foreach=fe)
            ob = Opt(param_groups(b, {"lr": 1e-3}, True), lr=1e-3, weight_decay=0.0, foreach=fe)
            train_steps(a, oa, None, bt)
            train_steps(b, ob, None, bt)
            assert same_params(a, b), (Opt.__name__, fe)


# ---------------------------------------------------------------- U3
def test_u3_group_lr_llrd_and_no_decay():
    tf = TinyTf()
    tr = {"lr": 1e-4, "head_lr": 1e-3, "crf_lr": 5e-3, "llrd": 0.5, "weight_decay": 0.01}
    pg = param_groups(tf, tr, True)
    of = {id(p): (g["lr"], g["weight_decay"]) for g in pg for p in g["params"]}
    L = 2
    for n, p in tf.named_parameters():
        lr, wd = of[id(p)]
        if n.startswith("enc.encoder.layer."):
            l = int(n.split(".")[3])
            want = 1e-4 * 0.5 ** (L - 1 - l)
        elif n.startswith("enc.embeddings."):
            want = 1e-4 * 0.5 ** L
        elif n.startswith("enc.pooler."):
            want = 1e-4
        elif n.startswith("crf."):
            want = 5e-3
        else:
            want = 1e-3
        assert math.isclose(lr, want, rel_tol=1e-12), (n, lr, want)
        nodecay = "LayerNorm" in n or n.rsplit(".", 1)[1].startswith("bias")
        assert wd == (0.0 if nodecay else 0.01), (n, wd)
    # crf_lr mặc định = head_lr; B1: bias_ih/bias_hh của LSTM không decay, CRF vẫn decay
    cfg, b1 = tiny_b1()
    pg = param_groups(b1, {"lr": 1e-3, "head_lr": 2e-3, "weight_decay": 0.1}, False)
    of = {id(p): (g["lr"], g["weight_decay"], g["group"]) for g in pg for p in g["params"]}
    for n, p in b1.named_parameters():
        lr, wd, g = of[id(p)]
        assert lr == (2e-3 if g in ("head", "crf") else 1e-3), (n, lr)
        assert wd == (0.0 if n.rsplit(".", 1)[1].startswith("bias") else 0.1), (n, wd)
    assert {n for n, p in b1.named_parameters() if of[id(p)][1] == 0.0} >= {"lstm.bias_ih_l0", "lstm.bias_hh_l1_reverse"}
    for k, v in (("llrd", 0.9), ("warmup_ratio", 0.1), ("lr_schedule_epochs", 10)):    # chỉ cho Transformer
        try:
            param_groups(b1, {"lr": 1e-3, k: v}, False)
            raise AssertionError(k)
        except ValueError:
            pass
    # cột LR: LLRD -> thêm lr_encoder_min (kể cả khi có warmup làm lr ban đầu = 0)
    opt, _, _ = build_optimizer(tf_cfg(llrd=0.5, warmup_steps=2), copy.deepcopy(tf), 5)
    cols = lr_columns(opt)
    assert cols == ["lr_embedding", "lr_encoder", "lr_encoder_min", "lr_head", "lr_crf"], cols
    assert set(lr_by_group(opt, cols).values()) == {0.0}                    # bước 0 của warmup


# ---------------------------------------------------------------- U4
def lr_trace(opt, sched, n):
    out = []
    for _ in range(n):
        out.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    return out


def test_u4_schedule():
    from transformers import get_linear_schedule_with_warmup
    base, nb = TinyTf(), 5
    for w in (0, 3):                                    # lr_schedule_epochs không đặt -> y hệt lịch cũ
        oa = torch.optim.AdamW(copy.deepcopy(base).parameters(), lr=1e-3, eps=1e-8, weight_decay=0.0)
        old = [x[0] for x in lr_trace(oa, get_linear_schedule_with_warmup(oa, w, 4 * nb), 4 * nb + 3)]
        ob, sb, info = build_optimizer(tf_cfg(warmup_steps=w), copy.deepcopy(base), nb)
        new = lr_trace(ob, sb, 4 * nb + 3)
        assert all(all(v == o for v in row) for row, o in zip(new, old)), w
        assert info["schedule_steps"] == 20 and info["warmup_steps"] == w
    # trần 2 epoch, lịch theo 4 epoch: 2 epoch đầu đi đúng lịch 4 epoch
    ob, sb, info = build_optimizer(tf_cfg(epochs=2, lr_schedule_epochs=4, warmup_steps=3), copy.deepcopy(base), nb)
    oa = torch.optim.AdamW(copy.deepcopy(base).parameters(), lr=1e-3, eps=1e-8, weight_decay=0.0)
    old = [x[0] for x in lr_trace(oa, get_linear_schedule_with_warmup(oa, 3, 4 * nb), 2 * nb)]
    assert [r[0] for r in lr_trace(ob, sb, 2 * nb)] == old and info["schedule_steps"] == 20
    # warmup_ratio thay warmup_steps; ceil(ratio × tổng bước), chống nhiễu dấu phẩy động (0,15 × 20 = 3,0000000000000004)
    for ratio, want in ((0.1, 2), (0.15, 3), (0.12, 3)):
        ob, sb, info = build_optimizer(tf_cfg(warmup_ratio=ratio, warmup_steps=99), copy.deepcopy(base), nb)
        assert info["warmup_steps"] == want, (ratio, info["warmup_steps"])
        tr_ = lr_trace(ob, sb, want + 1)
        assert tr_[0][0] == 0.0 and tr_[want][0] == 1e-3


# ---------------------------------------------------------------- U5
def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def same_rng(a, b):
    return a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[1], b[1])) and torch.equal(a[2], b[2])


def test_u5_measurements_are_read_only():
    for model, bt in [(tiny_b1()[1], None), (TinyTf(), tf_batches())]:
        b = bt[0] if bt else b1_batches(model)[0]
        one_backward(model, b)
        mon = Monitor(model)
        p0 = {k: v.clone() for k, v in model.state_dict().items()}
        g0 = {n: p.grad.clone() for n, p in model.named_parameters()}
        s0 = rng_state()
        mon.grad_norms()
        snap = mon.snapshot()
        mon.update_ratio(snap)
        crf_stats(model.crf.trans, model.crf.start, ["O", "B-a", "I-a", "B-b", "I-b"])
        env_info("cpu")
        if bt is None:
            T.predict_neural(model, model.featurize(ROWS), LABELS, 5, "cpu", with_loss=True)
        assert same_rng(s0, rng_state()), "RNG bị tiêu thụ"
        assert all(torch.equal(p0[k], v) for k, v in model.state_dict().items()), "tham số bị đổi"
        assert all(torch.equal(g0[n], p.grad) for n, p in model.named_parameters()), "gradient bị đổi"


# ---------------------------------------------------------------- U6
def test_u6_group_norms_sum_to_clip_total():
    for model, b in [(tiny_b1(char=True)[1], None), (TinyTf(), tf_batches()[0])]:
        b = b or b1_batches(model)[0]
        one_backward(model, b)
        mon = Monitor(model)
        gn = mon.grad_norms()
        total = nn.utils.clip_grad_norm_(model.parameters(), 1e9).item()       # 1e9: đo, không cắt
        s = math.sqrt(sum(gn[f"gn_{g}"] ** 2 for g in mon.groups))
        assert abs(s - total) / total < 1e-6, (s, total)
        if mon.layers:                                 # encoder = các lớp + pooler
            pool = math.sqrt(sum(p.grad.double().pow(2).sum().item() for n, p in model.named_parameters()
                                 if n.startswith("enc.pooler.")))
            enc = math.sqrt(sum(gn[f"gn_layer{l:02d}"] ** 2 for l in mon.layers) + pool ** 2)
            assert abs(enc - gn["gn_encoder"]) / gn["gn_encoder"] < 1e-6
            assert mon.grad_cols()[-2:] == ["gn_layer00", "gn_layer01"]


def test_u6b_update_ratio_known_delta():
    model = TinyTf()
    mon = Monitor(model)
    snap = mon.snapshot()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.startswith("crf."):
                p.add_(0.01)
    r = mon.update_ratio(snap)
    w = math.sqrt(sum(s.double().pow(2).sum().item() for (n, _), s in zip(mon.named, snap) if n.startswith("crf.")))
    want = 0.01 * math.sqrt(sum(p.numel() for n, p in model.named_parameters() if n.startswith("crf."))) / w
    assert abs(r["upd_crf"] - want) / want < 1e-5 and r["upd_head"] == 0.0 and r["upd_encoder"] == 0.0


# ---------------------------------------------------------------- U7
def test_u7_crf_stats_matches_t2():
    runs = sorted(glob.glob(str(ROOT / "experiments/runs/b1_bilstm_wd_s42_*/model.pt")))
    if not runs:                                       # clone mới: repo không chứa checkpoint
        import pytest
        pytest.skip("cần checkpoint B1wd seed 42")
    d = Path(runs[0]).parent
    sd = torch.load(runs[0], map_location="cpu", weights_only=True)
    tags = json.loads((d / "labels.json").read_text(encoding="utf-8"))["tags"]
    s = crf_stats(sd["crf.trans"], sd["crf.start"], tags)
    assert (round(s["B_to_I"], 2), round(s["invalid_mean"], 2), round(s["start_to_I"], 2)) == (1.30, -1.62, -2.31), s


# ---------------------------------------------------------------- phụ: dev loss, patience
def test_dev_loss_per_sentence():
    _, model = tiny_b1()
    f = model.featurize(ROWS)
    _, _, d5 = T.predict_neural(model, f, LABELS, 5, "cpu", with_loss=True)
    _, _, dall = T.predict_neural(model, f, LABELS, len(f), "cpu", with_loss=True)
    b = model.collate(f)
    with torch.no_grad():
        il, em, mask = model(b)
        ce, nll = nn.functional.cross_entropy(il, b["intent"]).item(), model.crf.nll(em, b["tags"], mask).item()
    for d in (d5, dall):
        assert abs(d["dev_loss_intent"] - ce) < 1e-5 and abs(d["dev_loss_slot"] - nll) < 1e-4, (d, ce, nll)
    tags_old, ints_old = T.predict_neural(model, f, LABELS, 5, "cpu")                # không with_loss: như cũ
    tags_new, ints_new, _ = T.predict_neural(model, f, LABELS, 5, "cpu", with_loss=True)
    assert tags_old == tags_new and ints_old == ints_new


def test_patience_semantics():
    assert T.patience_of({}) == 10 ** 9 and T.patience_of({"patience": None}) == 10 ** 9
    assert T.patience_of({"patience": 0}) == 10 ** 9 and T.patience_of({"patience": 10}) == 10


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    n = 0
    for k, fn in tests:
        try:
            fn()
        except BaseException as e:
            if type(e).__name__ != "Skipped":          # pytest.skip
                raise
            print("SKIP", k, e)
            continue
        n += 1
        print("PASS", k)
    print(f"{n}/{len(tests)} PASS")
