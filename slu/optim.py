"""P0-B: chia nhóm tham số, dựng optimizer + lịch LR. Spec: docs/spec_p0b_instrumentation.md §3–4.

Bốn nhóm logic, mỗi tham số thuộc ĐÚNG một nhóm (tên lạ -> báo lỗi, để B4 phải khai báo nhóm của mình):
  embedding  emb.*            | enc.embeddings.*              | pos.*, emb_ln.* (Transformer nhỏ, ablation A3)
  encoder    lstm.*, char.*   | enc.encoder.*, enc.pooler.*   | layers.*          (Transformer nhỏ)
  head       att_W/att_v, intent_head, slot_head
  crf        crf.*
Khi không bật tùy chọn mới (head_lr, crf_lr, llrd, weight_decay > 0), mọi nhóm có cùng LR và weight decay 0:
Adam/AdamW cập nhật từng phần tử độc lập nên kết quả bit-giống optimizer một nhóm cũ (tests/test_p0b.py U2).
"""
import math
import re

import torch

GROUPS = ("embedding", "encoder", "head", "crf")
_PREFIX = {
    "embedding": ("emb.", "enc.embeddings.", "pos.", "emb_ln."),
    "encoder": ("lstm.", "char.", "enc.encoder.", "enc.pooler.", "layers."),
    "head": ("att_W.", "att_v.", "intent_head.", "slot_head."),
    "crf": ("crf.",),
}
_LAYER = re.compile(r"^enc\.encoder\.layer\.(\d+)\.")
_SCHED_ONLY = ("warmup_ratio", "lr_schedule_epochs")         # chỉ có nghĩa khi có lịch LR


def group_of(name):
    hits = [g for g, ps in _PREFIX.items() if name.startswith(ps)]
    if len(hits) != 1:
        raise ValueError(f"tham số {name!r} thuộc {len(hits)} nhóm, cần đúng 1 (thêm tiền tố vào slu/optim.py)")
    return hits[0]


def layer_of(name):
    """Chỉ số lớp Transformer (enc.encoder.layer.<l>.*), None nếu không thuộc lớp nào."""
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def no_decay_names(model):
    """Tham số KHÔNG áp weight decay: bias (tên cuối bắt đầu bằng 'bias', gồm bias_ih/bias_hh của LSTM)
    và mọi tham số của nn.LayerNorm. CRF (start/end/trans) và embedding vẫn bị decay."""
    out = set()
    for mn, mod in model.named_modules():
        for pn, _ in mod.named_parameters(recurse=False):
            if pn.startswith("bias") or isinstance(mod, torch.nn.LayerNorm):
                out.add(f"{mn}.{pn}" if mn else pn)
    return out


def _lr_scale(name, gamma, n_layers):
    """LLRD: lớp l -> γ^(L-1-l); embedding -> γ^L; pooler, head, CRF -> 1."""
    if gamma is None:
        return 1.0
    l = layer_of(name)
    if l is not None:
        return gamma ** (n_layers - 1 - l)
    return gamma ** n_layers if name.startswith("enc.embeddings.") else 1.0


def param_groups(model, tr, transformer):
    """Danh sách param group cho torch.optim. Mỗi group mang thêm khóa 'group' (tên nhóm logic) để ghi log.
    transformer=False (B1, Transformer nhỏ): Adam LR hằng, trừ khi bật lr_schedule: linear."""
    lr = tr["lr"]
    head_lr = lr if tr.get("head_lr") is None else tr["head_lr"]
    crf_lr = head_lr if tr.get("crf_lr") is None else tr["crf_lr"]
    gamma = tr.get("llrd")
    if not transformer:
        bad = [k for k in ("llrd",) + (() if tr.get("lr_schedule") == "linear" else _SCHED_ONLY) if tr.get(k) is not None]
        if bad:
            raise ValueError(f"{bad} chỉ dùng cho model.type = transformer (mô hình khác dùng Adam LR hằng, "
                             "muốn có lịch LR phải đặt lr_schedule: linear; llrd thì không hỗ trợ)")
    wd = tr.get("weight_decay", 0.0) or 0.0
    nd = no_decay_names(model) if tr.get("wd_exclude_bias_norm", True) else set()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    L = max((layer_of(n) for n, _ in named if layer_of(n) is not None), default=-1) + 1
    base = {"embedding": lr, "encoder": lr, "head": head_lr, "crf": crf_lr}
    buckets = {}
    for n, p in named:
        g = group_of(n)
        key = (g, base[g] * _lr_scale(n, gamma, L), 0.0 if n in nd else wd)
        buckets.setdefault(key, []).append(p)
    return [{"params": ps, "lr": k[1], "weight_decay": k[2], "group": k[0]} for k, ps in buckets.items()]


def build_optimizer(cfg, model, n_batches):
    """Transformer: AdamW(eps 1e-8) + get_linear_schedule_with_warmup, như train.py cũ.
    Khác: lịch tính theo lr_schedule_epochs (mặc định = epochs); warmup_ratio (nếu có) thay warmup_steps,
    số bước warmup = ceil(ratio × tổng bước của lịch), giống HF Trainer.
    Còn lại (B1, Transformer nhỏ): Adam LR hằng, không scheduler, như cũ. lr_schedule: linear thì thêm đúng lịch
    tuyến tính ở trên cho Adam (kiểm tra độ nhạy, docs/spec_ablation_cuoi.md mục 8).
    Trả về (optimizer, scheduler hoặc None, info dict để ghi env.json)."""
    tr = cfg["train"]
    transformer = cfg["model"]["type"] == "transformer"
    groups = param_groups(model, tr, transformer)
    info = {"n_batches": n_batches, "groups": [
        {"group": g["group"], "lr": g["lr"], "weight_decay": g["weight_decay"], "n_tensors": len(g["params"]),
         "n_params": sum(p.numel() for p in g["params"])} for g in groups]}
    if transformer:
        opt = torch.optim.AdamW(groups, lr=tr["lr"], eps=1e-8, weight_decay=tr.get("weight_decay", 0.0))
    else:
        opt = torch.optim.Adam(groups, lr=tr["lr"])
    info["optimizer"] = type(opt).__name__
    if transformer or tr.get("lr_schedule") == "linear":
        from transformers import get_linear_schedule_with_warmup
        total = (tr.get("lr_schedule_epochs") or tr["epochs"]) * n_batches
        warmup = (math.ceil(round(tr["warmup_ratio"] * total, 9)) if tr.get("warmup_ratio") is not None
                  else tr.get("warmup_steps", 0))        # round: 0,15 × 20 = 3,0000000000000004 -> 3, không phải 4
        sched = get_linear_schedule_with_warmup(opt, warmup, total)
        info.update(schedule="linear", warmup_steps=warmup, schedule_steps=total)
    else:
        sched = None
        info.update(schedule="constant")
    return opt, sched, info


def lr_columns(opt):
    """Tên cột LR cố định theo run: lr_<nhóm> (LR lớn nhất của nhóm); thêm lr_<nhóm>_min nếu nhóm có nhiều LR (LLRD)."""
    by = {}
    for pg in opt.param_groups:          # initial_lr: LR gốc (scheduler có warmup đặt lr = 0 ngay từ đầu)
        by.setdefault(pg["group"], set()).add(pg.get("initial_lr", pg["lr"]))
    cols = []
    for g in GROUPS:
        if g in by:
            cols.append(f"lr_{g}")
            if len(by[g]) > 1:
                cols.append(f"lr_{g}_min")
    return cols


def lr_by_group(opt, cols):
    """LR hiện tại (bước sắp chạy) của từng nhóm, theo đúng các cột của lr_columns."""
    by = {}
    for pg in opt.param_groups:
        by.setdefault(pg["group"], []).append(pg["lr"])
    out = {}
    for c in cols:
        g = c[3:].removesuffix("_min")
        out[c] = min(by[g]) if c.endswith("_min") else max(by[g])
    return out
