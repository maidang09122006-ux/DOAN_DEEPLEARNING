"""P0-B: đo đạc trong lúc huấn luyện. Spec: docs/spec_p0b_instrumentation.md §5, §7.

Mọi hàm ở đây CHỈ ĐỌC: chạy dưới torch.no_grad(), không đổi tham số hay gradient, không gọi
random / np.random / torch.rand (tests/test_p0b.py U5). Nhờ vậy bật log không đổi kết quả huấn luyện.
"""
import csv
import math
import platform
import statistics as st
from importlib import metadata

import torch

from slu.optim import GROUPS, group_of, layer_of


# ---------------------------------------------------------------- CRF (chuyển từ scripts/training_dynamics.py)
def crf_stats(trans, start, tags):
    """Thống kê ma trận chuyển, cùng định nghĩa bảng T2 (docs/training_dynamics.md):
    B_to_I = TB T[B-x, I-x]; I_to_I = TB T[I-x, I-x]; invalid = mọi chuyển a -> I-x khác hai loại trên
    (sai luật IOB); start_to_I = TB start[I-x]; max_abs = max |T|."""
    T, S = trans.detach().float().cpu(), start.detach().float().cpu()
    bi, ii, inval = [], [], []
    for i, a in enumerate(tags):
        for j, b in enumerate(tags):
            if not b.startswith("I-"):
                continue
            x = b[2:]
            (bi if a == "B-" + x else ii if a == "I-" + x else inval).append(T[i, j].item())
    sI = [S[j].item() for j, b in enumerate(tags) if b.startswith("I-")]
    return {"B_to_I": st.mean(bi), "I_to_I": st.mean(ii), "invalid_mean": st.mean(inval), "invalid_max": max(inval),
            "start_to_I": st.mean(sI), "max_abs": T.abs().max().item()}


# ---------------------------------------------------------------- grad-norm và tỉ lệ cập nhật theo nhóm
def _root_sums(sq, keys, wanted):
    """sqrt(Σ sq[i]) theo từng khóa trong wanted (sq, keys song song)."""
    acc = {k: 0.0 for k in wanted}
    for s, k in zip(sq, keys):
        if k in acc:
            acc[k] += s
    return {k: math.sqrt(v) for k, v in acc.items()}


class Monitor:
    """Đo theo 4 nhóm logic (slu/optim.py) và, với Transformer, theo từng lớp enc.encoder.layer.<l>."""

    def __init__(self, model):
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.gkey = [group_of(n) for n, _ in self.named]
        self.groups = [g for g in GROUPS if g in self.gkey]
        self.lkey = [layer_of(n) for n, _ in self.named]
        self.layers = sorted({l for l in self.lkey if l is not None})

    def grad_cols(self):
        return [f"gn_{g}" for g in self.groups] + [f"gn_layer{l:02d}" for l in self.layers]

    def upd_cols(self):
        return [f"upd_{g}" for g in self.groups]

    @torch.no_grad()
    def grad_norms(self):
        """g_G = sqrt(Σ_{p∈G} ‖∇p‖²), đo TRƯỚC clipping. Chuẩn từng tensor tính như clip_grad_norm_ (float32),
        cộng bình phương bằng float64. grad None -> 0. NaN/inf giữ nguyên."""
        if not self.named:
            return {}
        dev = self.named[0][1].device
        norms = torch.stack([torch.linalg.vector_norm(p.grad.detach(), 2.0) if p.grad is not None
                             else torch.zeros((), device=dev) for _, p in self.named])
        sq = [x * x for x in norms.double().cpu().tolist()]
        out = {f"gn_{g}": v for g, v in _root_sums(sq, self.gkey, self.groups).items()}
        out.update({f"gn_layer{l:02d}": v for l, v in _root_sums(sq, self.lkey, self.layers).items()})
        return out

    @torch.no_grad()
    def snapshot(self):
        """Bản sao tham số trước optimizer.step() (B2: ~1,1 GB trên GPU, chỉ ở bước có ghi log)."""
        return [p.detach().clone() for _, p in self.named]

    @torch.no_grad()
    def update_ratio(self, before):
        """‖θ_G(sau) − θ_G(trước)‖ / ‖θ_G(trước)‖ qua một bước optimizer."""
        d = torch.stack([torch.linalg.vector_norm(p.detach() - b, 2.0) for (_, p), b in zip(self.named, before)])
        w = torch.stack([torch.linalg.vector_norm(b, 2.0) for b in before])
        d2 = [x * x for x in d.double().cpu().tolist()]
        w2 = [x * x for x in w.double().cpu().tolist()]
        num, den = _root_sums(d2, self.gkey, self.groups), _root_sums(w2, self.gkey, self.groups)
        return {f"upd_{g}": (num[g] / den[g] if den[g] > 0 else float("nan")) for g in self.groups}


# ---------------------------------------------------------------- môi trường
def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def env_info(device):
    """Phiên bản thư viện + phần cứng. Không ghi hostname hay đường dẫn máy. Không import transformers
    (chỉ đọc metadata) để không chạm vào trạng thái nào của run."""
    d = {"python": platform.python_version(), "torch": torch.__version__, "transformers": _ver("transformers"),
         "numpy": _ver("numpy"), "device": device, "cpu_threads": torch.get_num_threads()}
    if device == "cuda":
        d.update(gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(), cuda=torch.version.cuda,
                 cudnn=torch.backends.cudnn.version(),
                 gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
    return d


def gpu_mem_gb(device):
    return round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else ""


# ---------------------------------------------------------------- CSV ghi dần (run hỏng giữa chừng vẫn còn log)
class CsvLog:
    """Header lấy từ dòng đầu tiên và cố định cho cả run; ghi + flush từng dòng."""

    def __init__(self, path):
        self.path, self.f, self.w = path, None, None

    def write(self, row):
        if self.w is None:
            self.f = open(self.path, "w", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        if self.f:
            self.f.close()
