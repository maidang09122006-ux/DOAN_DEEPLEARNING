"""Unit test cho ba ablation cuối (docs/spec_ablation_cuoi.md §6). Chỉ CPU, dữ liệu giả, không cần checkpoint.

Chạy:  python -m pytest tests/test_ablation.py -q
"""
import copy
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import Labels  # noqa: E402
from slu.models.bilstm import BiLSTMJoint  # noqa: E402
from slu.models.small_transformer import SelfAttention, SmallTransformerJoint  # noqa: E402
from slu.optim import build_optimizer, group_of  # noqa: E402

ROWS = [{"tokens": t.split(), "tags": g.split(), "intent": i} for t, g, i in [
    ("bật đèn phòng khách giúp tôi", "O B-device B-room I-room O O", "bật"),
    ("tắt quạt", "O B-device", "tắt"),
    ("mở cửa nhà bếp", "O B-device B-room I-room", "mở"),
    ("tắt đèn sân", "O B-device B-room", "tắt")]]
LABELS = Labels(ROWS)
TRAIN = {"lr": 1e-2, "epochs": 1, "batch_size": 4}


def bilstm(seed=0, **m):
    torch.manual_seed(seed)
    cfg = {"model": {"type": "bilstm", "emb_dim": 16, "hidden": 8, "layers": 2, "dropout": 0.0, **m}, "train": TRAIN}
    return cfg, BiLSTMJoint(cfg, LABELS, ROWS)


def small_tf(seed=0, **m):
    torch.manual_seed(seed)
    cfg = {"model": {"type": "small_transformer", "emb_dim": 16, "heads": 4, "ffn": 32, "layers": 2, "dropout": 0.0,
                     "layer_dropout": 0.0, **m}, "train": TRAIN}
    return cfg, SmallTransformerJoint(cfg, LABELS, ROWS)


def fit(cfg, model, c, n=5):
    opt, _, _ = build_optimizer(cfg, model, 1)
    b = model.collate(model.featurize(ROWS))
    for _ in range(n):
        il, em, mask = model(b)
        loss = c * nn.functional.cross_entropy(il, b["intent"]) + (1 - c) * model.crf.nll(em, b["tags"], mask)
        opt.zero_grad()
        loss.backward()
        opt.step()


# ---------------------------------------------------------------- A2
def test_no_crf_is_token_softmax():
    cfg, m = bilstm(use_crf=False)
    fit(cfg, m, 0.5)
    assert all(p.abs().max() == 0 for p in m.crf.parameters())              # huấn luyện xong vẫn bằng 0
    b = m.collate(m.featurize(ROWS))
    _, em, mask = m(b)
    ce = nn.functional.cross_entropy(em[mask], b["tags"][mask], reduction="sum") / len(ROWS)
    assert torch.allclose(m.crf.nll(em, b["tags"], mask), ce, atol=1e-5)
    greedy = [em[i, :n].argmax(-1).tolist() for i, n in enumerate(mask.sum(1).tolist())]
    assert m.crf.decode(em, mask) == greedy


def test_use_crf_default_unchanged():
    a, b = bilstm()[1], bilstm(use_crf=True)[1]
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert all(p.requires_grad for p in a.crf.parameters())
    off = bilstm(use_crf=False)[1].state_dict()                             # tắt CRF không đổi khởi tạo phần còn lại
    assert all(torch.equal(v, off[k]) for k, v in a.state_dict().items() if not k.startswith("crf."))


# ---------------------------------------------------------------- A1
@pytest.mark.parametrize("c,frozen,moved", [(1.0, ("slot_head.", "crf."), "intent_head."),
                                            (0.0, ("intent_head.", "att_W.", "att_v."), "slot_head.")])
def test_single_task_leaves_other_head_untouched(c, frozen, moved):
    cfg, m = bilstm()
    before = copy.deepcopy(m.state_dict())
    fit(cfg, m, c)
    after = m.state_dict()
    for k in before:
        if k.startswith(frozen):
            assert torch.equal(before[k], after[k]), k
    assert not torch.equal(before[moved + "weight"], after[moved + "weight"])
    assert not torch.equal(before["emb.weight"], after["emb.weight"])


# ---------------------------------------------------------------- A3
def test_attention_matches_torch():
    torch.manual_seed(0)
    d, h = 16, 4
    mine, ref = SelfAttention(d, h, 0.0), nn.MultiheadAttention(d, h, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.q.weight, mine.k.weight, mine.v.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.q.bias, mine.k.bias, mine.v.bias]))
        ref.out_proj.weight.copy_(mine.o.weight)
        ref.out_proj.bias.copy_(mine.o.bias)
    x, mask = torch.randn(3, 6, d), torch.arange(6)[None] < torch.tensor([6, 4, 2])[:, None]
    y, _ = ref(x, x, x, key_padding_mask=~mask, need_weights=False)
    assert torch.allclose(mine(x, mask)[mask], y[mask], atol=1e-5)


def test_padding_does_not_change_output():
    m = small_tf()[1].eval()
    f = m.featurize(ROWS)
    il, em, mask = m(m.collate(f))
    for i in range(len(f)):
        il1, em1, _ = m(m.collate([f[i]]))
        n = int(mask[i].sum())
        assert torch.allclose(il[i], il1[0], atol=1e-5) and torch.allclose(em[i, :n], em1[0], atol=1e-5)


def test_position_matters_and_max_len():
    m = small_tf()[1].eval()
    f = m.featurize([{**ROWS[0], "tokens": ["đèn"] * 6}])
    _, em, _ = m(m.collate(f))
    assert (em[0, 0] - em[0, 5]).abs().max() > 1e-4                         # cùng âm tiết, khác vị trí
    with pytest.raises(ValueError):
        short = small_tf(max_len=3)[1]
        short(short.collate(f))


def test_small_transformer_params_and_overfit():
    cfg, m = small_tf()
    assert {group_of(n) for n, _ in m.named_parameters()} == {"embedding", "encoder", "head", "crf"}
    _, _, info = build_optimizer(cfg, m, 1)
    assert sum(g["n_params"] for g in info["groups"]) == sum(p.numel() for p in m.parameters())
    assert m.emb.weight[0].abs().max() == 0                                 # hàng <pad> bằng 0
    fit(cfg, m, 0.5, n=150)
    m.eval()
    b = m.collate(m.featurize(ROWS))
    il, em, mask = m(b)
    assert il.argmax(-1).tolist() == b["intent"].tolist()
    assert m.crf.decode(em, mask) == [r[:n].tolist() for r, n in zip(b["tags"], mask.sum(1).tolist())]


# ---------------------------------------------------------------- mục 8: lịch LR tùy chọn cho mô hình tự cài
@pytest.mark.parametrize("make", [bilstm, small_tf])
def test_optional_linear_schedule(make):
    cfg, model = make()
    assert build_optimizer(cfg, model, 10)[1] is None                       # mặc định: LR hằng như cũ
    tr = {**TRAIN, "epochs": 4, "lr_schedule": "linear", "warmup_ratio": 0.1}
    opt, sched, info = build_optimizer({**cfg, "train": tr}, model, 10)
    assert (info["optimizer"], info["warmup_steps"], info["schedule_steps"]) == ("Adam", 4, 40)
    lrs = []
    for _ in range(41):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == 0 and lrs[4] == max(lrs) == TRAIN["lr"] and lrs[40] == 0
    for bad in ({"warmup_ratio": 0.1}, {"lr_schedule": "linear", "llrd": 0.9}):      # quên bật lịch, hoặc LLRD
        with pytest.raises(ValueError):
            build_optimizer({**cfg, "train": {**TRAIN, **bad}}, model, 10)
