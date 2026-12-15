"""P0-4 C6 (docs/spec_p04_lr_schedule.md §8): kiểm tra config TRƯỚC khi đẩy kernel. Chỉ CPU, không tải gì.

Với mỗi config: dựng optimizer thật (slu.optim.build_optimizer) trên RoBERTa tí hon 12 lớp, cùng tên tham số với
XLM-R base (enc.embeddings.*, enc.encoder.layer.0..11.*, enc.pooler.*), cùng thuộc tính head/CRF với TransformerJoint.
Đối chiếu LR, weight decay của TỪNG tham số với công thức viết độc lập ở đây, số bước warmup và tổng bước của lịch,
rồi in bảng để so với spec §3. Sai -> AssertionError.

Chạy: python -I -X utf8 scripts/p04_precheck.py configs/p04_r1.yaml configs/p04_r2.yaml ...
"""
import math
import sys
from pathlib import Path

import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.crf import CRF  # noqa: E402
from slu.optim import build_optimizer  # noqa: E402

NB = 421          # số batch/epoch của B2 + A + B
N_TAGS = 9


class TinyXLMR(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import XLMRobertaConfig, XLMRobertaModel
        torch.manual_seed(0)
        c = XLMRobertaConfig(vocab_size=60, hidden_size=16, num_hidden_layers=12, num_attention_heads=2,
                             intermediate_size=32, max_position_embeddings=40, type_vocab_size=1)
        self.enc = XLMRobertaModel(c)
        self.drop = nn.Dropout(0.1)
        self.intent_head = nn.Linear(16, 3)
        self.slot_head = nn.Linear(16, N_TAGS)
        self.crf = CRF(N_TAGS)


def expected(model, tr):
    """(lr, wd) mong đợi cho từng tên tham số, viết lại độc lập với slu/optim.py."""
    lr, g = tr["lr"], tr.get("llrd")
    head = tr.get("head_lr") if tr.get("head_lr") is not None else lr
    crf = tr.get("crf_lr") if tr.get("crf_lr") is not None else head
    wd = tr.get("weight_decay", 0.0) or 0.0
    ln = {f"{mn}.{pn}" for mn, m in model.named_modules() if isinstance(m, nn.LayerNorm) for pn, _ in m.named_parameters(recurse=False)}
    out = {}
    for n, _ in model.named_parameters():
        if n.startswith("enc.embeddings."):
            v = lr * (g ** 12 if g else 1)
        elif n.startswith("enc.encoder.layer."):
            v = lr * (g ** (11 - int(n.split(".")[3])) if g else 1)
        elif n.startswith("enc.pooler."):
            v = lr
        elif n.startswith(("intent_head.", "slot_head.")):
            v = head
        elif n.startswith("crf."):
            v = crf
        else:
            raise AssertionError(n)
        out[n] = (v, 0.0 if (n.split(".")[-1].startswith("bias") or n in ln) else wd)
    return out


def check(path):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    tr = cfg["train"]
    assert cfg.get("predict_test") is False, f"{path}: thiếu predict_test: false"
    assert cfg["model"]["type"] == "transformer"
    model = TinyXLMR()
    opt, sched, info = build_optimizer(cfg, model, NB)
    want = expected(model, tr)
    pid = {id(p): n for n, p in model.named_parameters()}
    seen = set()
    for pg in opt.param_groups:
        for p in pg["params"]:
            n = pid[id(p)]
            seen.add(n)
            lr0, wd = pg["initial_lr"], pg["weight_decay"]
            assert math.isclose(lr0, want[n][0], rel_tol=1e-12) and wd == want[n][1], (path, n, lr0, wd, want[n])
    assert seen == set(want), "thiếu tham số trong optimizer"
    T = (tr.get("lr_schedule_epochs") or tr["epochs"]) * NB
    w = math.ceil(tr["warmup_ratio"] * T - 1e-9) if tr.get("warmup_ratio") is not None else tr.get("warmup_steps", 0)
    assert (info["warmup_steps"], info["schedule_steps"]) == (w, T), (info, w, T)
    lrs = []                                       # chạy lịch thật (không cập nhật tham số) để lấy ΣLR của CRF
    crf_pg = next(pg for pg in opt.param_groups if pg["group"] == "crf")
    for _ in range(T):
        lrs.append(crf_pg["lr"])
        sched.step()
    peak_at = max(range(T), key=lambda i: lrs[i])
    enc = sorted({pg["initial_lr"] for pg in opt.param_groups if pg["group"] == "encoder"})
    emb = sorted({pg["initial_lr"] for pg in opt.param_groups if pg["group"] == "embedding"})
    print(f"{Path(path).stem:12s} epoch {tr['epochs']:2d} | lịch {T:6d} bước, warmup {w:4d}, LR CRF đạt đỉnh ở bước {peak_at + 1} | "
          f"wd {tr.get('weight_decay', 0)} | embedding {emb[0]:.3e} | encoder {enc[0]:.3e}..{enc[-1]:.3e} | "
          f"head {next(pg['initial_lr'] for pg in opt.param_groups if pg['group'] == 'head'):.1e} | "
          f"CRF {crf_pg['initial_lr']:.1e} | ΣLR CRF cả lịch {sum(lrs):.4f} | patience {tr.get('patience')} | "
          f"clip {tr.get('max_grad_norm')} | save_model {cfg.get('save_model', True)}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        check(p)
    print("OK", len(sys.argv) - 1, "config")
