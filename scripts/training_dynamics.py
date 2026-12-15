"""P0-A: hình + bảng về quá trình huấn luyện, chỉ từ log / checkpoint / dự đoán dev có sẵn.

Spec: docs/spec_p0a_training_dynamics.md. Không train lại, không cần GPU, KHÔNG đọc file test.

Chạy:  python -I -X utf8 scripts/training_dynamics.py [--out docs/fig/train] [--fmt png,svg]
                                                       [--skip-weights] [--probe-seed 42] [--no-unk-probe]
Ra:    docs/fig/train/H1..H4.{png,svg}, docs/training_dynamics.md, docs/training_dynamics.json
Mã thoát 1 nếu một kiểm tra hồi quy (§7 của spec) không khớp.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- khai báo họ mô hình
# thư mục (bỏ _s<seed>_<time>) -> (tên hiển thị, nhóm màu, có augment không)
FAMILIES = {
    "b1_bilstm":             ("B1 (patience 5)", "B1", False),
    "b1_bilstm_p10":         ("B1 (patience 10)", "B1", False),
    "b1_bilstm_wd":          ("B1wd", "B1", False),
    "b1c_bilstm_char":       ("B1c", "B1", False),
    "b1c_bilstm_char_wd":    ("B1c-wd", "B1", False),
    "g4_b1wd_noise_q0.5":    ("B1wd + B", "B1", True),
    "b2_xlmr":               ("B2", "B2", False),
    "g4_b2_sub_p0.5":        ("B2 + A", "B2", True),
    "g4_b2_noise_q0.5":      ("B2 + B", "B2", True),
    "g4_b2_sub0.5_noise0.5": ("B2 + A + B", "B2", True),
    "b3_phobert":            ("B3", "B3", False),
    "g4_b3_noise_q0.5":      ("B3 + B", "B3", True),
}
EXCLUDED_PREFIX = ("repro_phoatis",)          # dữ liệu khác (PhoATIS)
SMOKE_PREFIX = ("p0b_smoke", "p04_")         # P0-B smoke; P0-4 (lịch LR khác, phân tích ở p04_analysis.py) -> không thuộc P0-A
# Bảng màu tham chiếu (dataviz, 3 slot đầu đạt mọi cặp CVD); màu đi theo họ, không theo thứ hạng
COLOR = {"B1": "#257de0", "B2": "#f47230", "B3": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
INPUT_UNIT = {"B1wd": "âm tiết (từ điển đóng)", "B1c-wd": "âm tiết + ký tự (char-CNN)",
              "B2": "subword SentencePiece", "B3": "từ (underthesea) + BPE"}
N_TOP_SLOTS = 6                                # H4: O + B/I của 6 loại slot phổ biến nhất


# ---------------------------------------------------------------- đọc file (chặn test)
def _guard(p):
    rel = str(Path(p).resolve().relative_to(ROOT)).lower()
    assert "test" not in rel, f"P0-A không được đọc file test: {rel}"
    return p


def read_jsonl(p):
    with open(_guard(p), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def read_yaml(p):
    import yaml
    with open(_guard(p), encoding="utf-8") as f:
        return yaml.safe_load(f)


def torch_load(p):
    import torch
    return torch.load(_guard(p), map_location="cpu", mmap=True, weights_only=True)


# ---------------------------------------------------------------- nạp run
def load_runs(root=ROOT, warn=print):
    """Trả về {family: [run, ...]} (run = dict), sắp theo seed. Run trùng tên phải có log giống hệt."""
    paths = glob.glob(str(root / "experiments/runs/*/train_log.csv")) + \
        glob.glob(str(root / "experiments/kaggle/*/unz/runs/*/train_log.csv"))
    seen, fams, excluded = {}, defaultdict(list), []
    for p in sorted(paths):
        d = Path(p).parent
        m = re.match(r"^(.*)_s(\d+)_\d{4}-\d{6}$", d.name)
        if not m:
            warn(f"[bỏ qua] tên run lạ: {d.name}")
            continue
        fam, seed = m.group(1), int(m.group(2))
        if fam.startswith(EXCLUDED_PREFIX):
            excluded.append(d.name)
            continue
        if fam.startswith(SMOKE_PREFIX):
            continue
        with open(_guard(p), encoding="utf-8") as f:
            raw = f.read()
        if d.name in seen:
            if seen[d.name] != raw:
                raise SystemExit(f"Run trùng tên nhưng log khác nhau: {d.name}")
            continue
        seen[d.name] = raw
        rows = list(csv.DictReader(raw.splitlines()))
        cfg = read_yaml(d / "config.yaml")
        tr = cfg["train"]
        sel = [float(r["select"]) for r in rows]
        best = sel.index(max(sel)) + 1                                 # epoch đầu tiên đạt max (khớp '>' ngặt)
        n, cap, pat = len(rows), tr["epochs"], tr.get("patience", 10 ** 9)
        if cfg.get("_max_steps"):
            stop = "?"
        elif n == cap:
            stop = "trần" + (" (còn tăng)" if best > n - 5 else "")
        elif n - best == pat:
            stop = "early"
        else:
            stop = "?"
        fams[fam].append({
            "name": d.name, "dir": d, "fam": fam, "seed": seed, "cfg": cfg, "stop": stop,
            "hw": "GPU Kaggle" if "kaggle" in d.parts else "CPU",
            "epoch": [int(r["epoch"]) for r in rows], "loss": [float(r["loss"]) for r in rows],
            "sec": [float(r["sec"]) for r in rows], "select": sel, "best": best, "n": n,
            "intent": [float(r["dev_intent"]) for r in rows], "slot": [float(r["dev_slot_f1"]) for r in rows]})
    for v in fams.values():
        v.sort(key=lambda r: r["seed"])
    return dict(fams), excluded


def n_batches(run, n_train):
    tr = run["cfg"]["train"]
    lim = run["cfg"]["data"].get("train_limit")
    return math.ceil(min(n_train, lim or n_train) / tr["batch_size"])


# ---------------------------------------------------------------- lịch LR (tính lại từ code + config)
def lr_per_step(run, nb):
    """LR của từng bước. B2/B3: get_linear_schedule_with_warmup; B1: Adam LR hằng."""
    tr = run["cfg"]["train"]
    lr0, steps = tr["lr"], run["n"] * nb
    if run["cfg"]["model"]["type"] != "transformer":
        return [lr0] * steps
    T, w = tr["epochs"] * nb, tr.get("warmup_steps", 0) or 0
    f = lambda t: t / max(1, w) if t < w else max(0.0, (T - t) / max(1, T - w))
    return [lr0 * f(t) for t in range(steps)]


def lr_stats(run, nb):
    lrs = lr_per_step(run, nb)
    b = run["best"] * nb
    peak = run["cfg"]["train"]["lr"]
    return {"lr_at_best_pct": 100 * lrs[b - 1] / peak, "cum_at_best": sum(lrs[:b]), "cum_at_end": sum(lrs)}


# ---------------------------------------------------------------- CRF
def crf_summary(sd, tags):
    """P0-B: định nghĩa chuyển sang slu/instrument.py (train.py dùng chung để log theo epoch)."""
    from slu.instrument import crf_stats
    return crf_stats(sd["crf.trans"], sd["crf.start"], tags)


def invalid_I(pred_rows):
    bad = tot = 0
    for p in pred_rows:
        prev = "O"
        for t in p["pred_tags"]:
            if t.startswith("I-"):
                tot += 1
                bad += prev not in ("B-" + t[2:], t)
            prev = t
    return bad, tot


def repair(tags):
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and prev not in ("B-" + t[2:], t):
            t = "B-" + t[2:]
        out.append(t)
        prev = t
    return out


def strict_f1(pairs):
    from slu.metrics import strict_spans
    tp = npred = ngold = 0
    for g, p in pairs:
        G, P = set(strict_spans(g)), set(strict_spans(p))
        tp += len(G & P); npred += len(P); ngold += len(G)
    return 2 * tp / (npred + ngold)


def param_groups(sd):
    g = Counter()
    for k, v in sd.items():
        if not v.is_floating_point():
            continue
        if k.startswith(("emb.", "enc.embeddings.")):
            g["embedding"] += v.numel()
        elif k.startswith(("lstm.", "char.", "enc.encoder.", "enc.pooler.")):
            g["encoder"] += v.numel()
        else:                                    # att_*, intent_head, slot_head, crf
            g["head_crf"] += v.numel()
    g["total"] = sum(g.values())
    return dict(g)


# ---------------------------------------------------------------- probe <unk>
def unk_probe(run, train):
    """Dựng lại mô hình lúc khởi tạo như train.py (set_seed trước khi dựng), so hàng <unk> với checkpoint."""
    import random
    import numpy as np
    import torch
    from slu.data import Labels
    from slu.models.bilstm import BiLSTMJoint
    seed = run["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    labels = Labels(train)
    model = BiLSTMJoint(run["cfg"], labels, train)
    init = model.emb.weight.detach().half().float()                 # checkpoint lưu fp16
    fin = torch_load(run["dir"] / "model.pt")["emb.weight"].float()
    if init.shape != fin.shape:
        return {"ok": False, "why": f"shape {tuple(init.shape)} != {tuple(fin.shape)}"}
    diff = (fin - init).abs().max(dim=1).values                     # thay đổi lớn nhất mỗi hàng
    changed = diff > 0
    others = changed[2:]
    ok = bool(diff[0] == 0 and others.float().mean() > 0.99)        # pad không đổi, gần như mọi từ train đổi
    return {"ok": ok, "unk_changed": bool(changed[1]), "unk_max_abs_change": diff[1].item(),
            "unk_l2_change": (fin[1] - init[1]).norm().item(), "unk_norm": fin[1].norm().item(),
            "frac_vocab_rows_changed": others.float().mean().item(),
            "median_l2_change_vocab": (fin[2:] - init[2:]).norm(dim=1).median().item(),
            "vocab": int(fin.shape[0]),
            "why": "" if ok else "không tái tạo được trọng số khởi tạo (thứ tự RNG khác?)"}


# ---------------------------------------------------------------- vẽ
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 200, "svg.hashsalt": "p0a",
        "lines.linewidth": 1.4, "axes.titlelocation": "left"})
    return plt


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def comma_axis(ax, which="y", nd=None):
    from matplotlib.ticker import FuncFormatter
    def f(v, _):
        s = f"{v:g}" if nd is None else f"{v:.{nd}f}"
        return s.replace(".", ",")
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(FuncFormatter(f))


def save(fig, out, name, fmts):
    for ext in fmts:
        kw = {"metadata": {"Date": None}} if ext == "svg" else {"metadata": {"Software": None}} if ext == "png" else {}
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)


def cap_line(ax, cap=50):
    ax.axvline(cap, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.text(cap, ax.get_ylim()[1], " trần\n 50 ep", va="top", ha="left", fontsize=7, color=INK2)


def fig_h1(plt, fams, nb_of, out, fmts):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for fam in ["b1_bilstm_wd", "b2_xlmr", "b3_phobert"]:
        disp, grp, _ = FAMILIES[fam]
        c = COLOR[grp]
        for k, r in enumerate(fams[fam]):
            nb = nb_of(r)
            lb = [x / nb for x in r["loss"]]
            sel = [100 * x for x in r["select"]]
            lab = f"{disp} (3 seed)" if k == 0 else None
            axes[0].plot(r["epoch"], lb, color=c, lw=1.1, alpha=0.9, label=lab)
            for ax in axes[1:]:
                ax.plot(r["epoch"], sel, color=c, lw=1.1, alpha=0.9, label=lab)
            b = r["best"]
            axes[0].plot(b, lb[b - 1], "o", ms=5, color=c, mec="white", mew=1)
            axes[2].plot(b, sel[b - 1], "o", ms=5, color=c, mec="white", mew=1)
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Loss train / batch (log)")
    axes[1].set_title("(b) Dev select: 15 epoch đầu")
    axes[2].set_title("(c) Dev select: vùng hội tụ")
    axes[1].set_ylabel("dev select (%)")
    axes[1].set_xlim(0.5, 15.5); axes[1].set_ylim(40, 95)
    axes[2].set_xlim(0, 52); axes[2].set_ylim(86, 94)
    axes[0].set_xlim(0, 52)
    for ax in axes:
        ax.set_xlabel("epoch")
        comma_axis(ax)
    cap_line(axes[0]); cap_line(axes[2])
    axes[1].legend(loc="lower right")
    fig.text(0.0, -0.05, "select = trung bình (Intent Acc, Slot F1) trên dev. Mỗi đường = 1 seed; chấm = best epoch "
             "(checkpoint được giữ). Loss đo khi dropout bật;\nhệ số c: B1 0,5 – B2/B3 0,45, nên chỉ so hình dạng "
             "loss giữa các họ. Ô (c) cắt trục y từ 86.", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, out, "H1_duong_cong_huan_luyen", fmts)
    plt.close(fig)


def fig_h2(plt, fams, out, fmts):
    pairs = [("b1_bilstm_wd", "g4_b1wd_noise_q0.5"), ("b2_xlmr", "g4_b2_noise_q0.5"), ("b3_phobert", "g4_b3_noise_q0.5")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, (base, aug) in zip(axes, pairs):
        c = COLOR[FAMILIES[base][1]]
        for fam, ls, filled in [(base, "-", True), (aug, (0, (4, 2)), False)]:
            for k, r in enumerate(fams[fam]):
                sel = [100 * x for x in r["select"]]
                ax.plot(r["epoch"], sel, color=c, ls=ls, lw=1.1, alpha=0.9,
                        label=FAMILIES[fam][0] if k == 0 else None)
                b = r["best"]
                ax.plot(b, sel[b - 1], "o", ms=5, color=c if filled else "white", mec=c, mew=1.3, zorder=3)
        ax.set_ylim(80, 94)
        ax.set_xlim(0, 52)
        ax.set_title(FAMILIES[base][0] + " và + B")
        ax.set_xlabel("epoch")
        comma_axis(ax)
        cap_line(ax)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("dev select (%) – trục y cắt từ 80")
    fig.text(0.0, -0.05, "Nét liền = không augment, nét đứt = + B (nhiễu trực tuyến q = 0,5). "
             "Chấm đặc/rỗng = best epoch của từng seed.", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, out, "H2_augment_va_hoi_tu", fmts)
    plt.close(fig)


def fig_h3(plt, fams, nb_of, crf_b1_invalid, out, fmts):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    r1, r2, r3 = fams["b1_bilstm_wd"][0], fams["b2_xlmr"][0], fams["b3_phobert"][0]
    nb = nb_of(r2)
    full = dict(r2, n=r2["cfg"]["train"]["epochs"])               # lịch đầy đủ 50 epoch (để vẽ)
    lrs = lr_per_step(full, nb)
    ep = list(range(1, full["n"] + 1))
    mean_ep = [st.mean(lrs[(e - 1) * nb:e * nb]) for e in ep]
    cum2 = [sum(lrs[:e * nb]) for e in ep]
    lr1 = r1["cfg"]["train"]["lr"]
    cum1 = [lr1 * nb_of(r1) * e for e in ep]
    a, b = axes
    a.plot(ep, [lr1] * len(ep), color=COLOR["B1"], label="B1: Adam 1e-3, không lịch")
    a.plot(ep, mean_ep, color=COLOR["B2"], label="B2, B3: AdamW 4e-5, giảm tuyến tính về 0")
    b.plot(ep, cum1, color=COLOR["B1"], label="B1")
    b.plot(ep, cum2, color=COLOR["B2"], label="B2, B3")
    for fam, curve_lr, curve_cum in [("b1_bilstm_wd", None, cum1), ("b2_xlmr", mean_ep, cum2), ("b3_phobert", mean_ep, cum2)]:
        c = COLOR[FAMILIES[fam][1]]
        for k, r in enumerate(fams[fam]):
            e = r["best"]
            lab = f"best epoch {FAMILIES[fam][0]}" if k == 0 else None
            a.plot(e, lr1 if curve_lr is None else curve_lr[e - 1], "o", ms=5, color=c, mec="white", mew=1, label=lab)
            b.plot(e, curve_cum[e - 1], "o", ms=5, color=c, mec="white", mew=1)
    a.set_yscale("log"); b.set_yscale("log")
    a.set_ylim(3e-7, 2.5e-3)
    a.set_title("(a) LR trung bình mỗi epoch (thang log)")
    b.set_title("(b) LR cộng dồn Σ lr (thang log)")
    b.axhline(crf_b1_invalid, color=INK2, lw=0.8, ls=(0, (1, 2)))
    b.text(50, crf_b1_invalid * 0.8, f"|chuyển không hợp lệ| CRF B1wd học được ≈ {vn(crf_b1_invalid, 2)}",
           fontsize=7, color=INK2, ha="right", va="top")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.set_xlim(0, 51)
    comma_axis(b)
    a.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=7)
    b.legend(loc="lower right", fontsize=7)
    fig.text(0.0, -0.04, "Tính lại từ code + config (lịch LR tất định, không đo). Với Adam, mỗi bước thường dịch một trọng số "
             "không quá cỡ lr (xấu nhất ≈ 3·lr),\nnên Σ lr là thước đo cỡ của quãng đường tối đa một tham số CRF "
             "có thể đi: B2 ≈ 0,3 (< 1 kể cả nhân 3), trong khi CRF của B1wd đã dịch ≈ 1,6.", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, out, "H3_lich_lr", fmts)
    plt.close(fig)


def fig_h4(plt, mats, tags, top_types, out, fmts):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    sub = ["O"] + [p + t for t in top_types for p in ("B-", "I-")]
    idx = [tags.index(t) for t in sub]
    cmap = LinearSegmentedColormap.from_list("div", ["#a3191a", "#ec4647", "#efefef", "#338ced", "#0f4a96"])
    Ms = {k: m[np.ix_(idx, idx)] for k, m in mats.items()}
    vmax = max(float(np.abs(m).max()) for m in Ms.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.3), constrained_layout=True)
    for k, (ax, (title, M)) in enumerate(zip(axes, Ms.items())):
        im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(sub))); ax.set_yticks(range(len(sub)))
        ax.set_xticklabels(sub, rotation=90, fontsize=6.5)
        ax.set_yticklabels(sub if k == 0 else [], fontsize=6.5)
        ax.tick_params(length=0)
        ax.grid(False)
        for i, a in enumerate(sub):
            for j, b in enumerate(sub):
                if b.startswith("I-") and a not in ("B-" + b[2:], b):
                    ax.text(j, i, "×", ha="center", va="center", fontsize=6,
                            color="white" if abs(M[i, j]) > 0.45 * vmax else INK2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("nhãn sau (đến)")
        if k == 0:
            ax.set_ylabel("nhãn trước (từ)")
        for s_ in ax.spines.values():
            s_.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("điểm chuyển trans[từ, đến]")
    comma_axis(cb.ax, nd=1)
    fig.text(0.0, -0.09, f"O + B/I của {len(top_types)} loại slot nhiều nhất trong train; seed 42; cùng thang màu, tâm 0 = xám. "
             "× = chuyển không hợp lệ theo IOB2\n(→ I-x mà nhãn trước không phải B-x/I-x). Khởi tạo uniform(−0,1; 0,1): "
             "B2 sau huấn luyện vẫn gần như xám toàn bộ.", fontsize=7, color=INK2)
    save(fig, out, "H4_ma_tran_chuyen_crf", fmts)
    plt.close(fig)


# ---------------------------------------------------------------- bảng markdown
def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows)


def slash(xs, f=str):
    return "/".join(f(x) for x in xs)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/fig/train")
    ap.add_argument("--fmt", default="png,svg")
    ap.add_argument("--skip-weights", action="store_true")
    ap.add_argument("--probe-seed", type=int, default=42)
    ap.add_argument("--no-unk-probe", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    fmts = [f for f in args.fmt.split(",") if f]
    warns = []
    warn = lambda s: (warns.append(s), print("CẢNH BÁO", s))

    train = read_jsonl(ROOT / "data/processed/vnslu/train.jsonl")
    dev_gold = {r["id"]: r for r in read_jsonl(ROOT / "data/processed/vnslu/eval_sets/dev/orig.jsonl")}
    fams, excluded = load_runs(warn=warn)
    nb_of = lambda r: n_batches(r, len(train))
    main_f = [f for f in FAMILIES if f in fams]
    J = {"n_train": len(train), "excluded": excluded, "families": {}, "single_seed": {}}

    # ---- T1 hội tụ
    t1 = []
    for fam in fams:
        R = fams[fam]
        recs = []
        for r in R:
            nb, sel = nb_of(r), r["select"]
            sb = sel[r["best"] - 1]
            e95 = next(i + 1 for i, x in enumerate(sel) if x >= 0.95 * sb)
            e99 = next(i + 1 for i, x in enumerate(sel) if x >= 0.99 * sb)
            recs.append({"seed": r["seed"], "run": r["name"], "hw": r["hw"], "n_epochs": r["n"], "best": r["best"],
                         "stop": r["stop"], "loss_b_ep1": r["loss"][0] / nb, "loss_b_best": r["loss"][r["best"] - 1] / nb,
                         "sel": {k: (sel[k - 1] if len(sel) >= k else None) for k in (1, 5, 10)}, "sel_best": sb,
                         "ep95": e95, "ep99": e99, "sec_median": st.median(r["sec"])})
        (J["families"] if fam in FAMILIES else J["single_seed"])[fam] = {"runs": recs}
        if fam not in FAMILIES:
            continue
        mean_at = lambda k: "–" if any(x["sel"][k] is None for x in recs) else vn(100 * st.mean(x["sel"][k] for x in recs))
        t1.append([FAMILIES[fam][0], len(recs), slash(x["n_epochs"] for x in recs), slash(x["best"] for x in recs),
                   slash(x["stop"] for x in recs),
                   vn(st.mean(x["loss_b_ep1"] for x in recs), 2) + " → " + vn(st.mean(x["loss_b_best"] for x in recs), 2),
                   f"{mean_at(1)} / {mean_at(5)} / {mean_at(10)} / {vn(100 * st.mean(x['sel_best'] for x in recs))}",
                   slash(x["ep95"] for x in recs), slash(x["ep99"] for x in recs),
                   f"{st.median(x['sec_median'] for x in recs):.0f} ({recs[0]['hw']})"])
    t1.sort(key=lambda row: list(FAMILIES.values()).index(next(v for v in FAMILIES.values() if v[0] == row[0])))

    # ---- T4 LR
    t4 = []
    for fam in main_f:
        for r in fams[fam]:
            s = lr_stats(r, nb_of(r))
            J["families"][fam]["runs"][[x["seed"] for x in J["families"][fam]["runs"]].index(r["seed"])]["lr"] = s
            if fam in ("b1_bilstm_wd", "b2_xlmr", "b3_phobert", "g4_b2_sub0.5_noise0.5", "g4_b3_noise_q0.5", "g4_b1wd_noise_q0.5"):
                t4.append([FAMILIES[fam][0], r["seed"], r["best"], r["n"], vn(s["lr_at_best_pct"], 0) + "%",
                           vn(s["cum_at_best"], 2), vn(s["cum_at_end"], 2)])

    # ---- T2 (phần từ dự đoán): I- không hợp lệ + thử sửa IOB, cộng/trung bình 3 seed
    t2_pred = {}
    for fam in main_f:
        bad = tot = 0
        f_before, f_after, nfix = [], [], 0
        for r in fams[fam]:
            p = r["dir"] / "suite_preds" / "orig.jsonl"
            if not p.exists():
                warn(f"thiếu {p.relative_to(ROOT)}")
                continue
            P = read_jsonl(p)
            b_, t_ = invalid_I(P)
            bad += b_; tot += t_
            pairs = [(dev_gold[x["id"]]["tags"], x["pred_tags"]) for x in P]
            rep = [(g, repair(x)) for g, x in pairs]
            nfix += sum(x != y for (_, x), (_, y) in zip(pairs, rep))
            f_before.append(strict_f1(pairs)); f_after.append(strict_f1(rep))
        if f_before:
            t2_pred[fam] = {"invalid_I": bad, "total_I": tot, "f1": 100 * st.mean(f_before),
                            "f1_repaired": 100 * st.mean(f_after), "sent_repaired": nfix, "n_seeds": len(f_before)}
            J["families"][fam]["pred"] = t2_pred[fam]

    # ---- trọng số: CRF, tham số, probe <unk>
    crf, params, mats, probe = {}, {}, {}, {}
    tags = json.load(open(_guard(fams["b2_xlmr"][0]["dir"] / "labels.json"), encoding="utf-8"))["tags"]
    if not args.skip_weights:
        import numpy as np
        for fam in main_f:
            for r in fams[fam]:
                p = r["dir"] / "model.pt"
                if not p.exists():
                    warn(f"thiếu {p.relative_to(ROOT)}")
                    continue
                tg = json.load(open(_guard(r["dir"] / "labels.json"), encoding="utf-8"))["tags"]
                sd = torch_load(p)
                s = crf_summary(sd, tg)
                J["families"][fam]["runs"][[x["seed"] for x in J["families"][fam]["runs"]].index(r["seed"])]["crf"] = s
                if r["seed"] == args.probe_seed:
                    crf[fam] = s
                    params[fam] = param_groups(sd)
                    if fam in ("b1_bilstm_wd", "b2_xlmr"):
                        assert tg == tags, "tập tag khác nhau giữa các run"
                        mats[fam] = sd["crf.trans"].float().numpy()
                del sd
        if not args.no_unk_probe:
            for fam in ("b1_bilstm", "b1_bilstm_wd", "b1c_bilstm_char", "b1c_bilstm_char_wd"):
                r = next((x for x in fams.get(fam, []) if x["seed"] == args.probe_seed), None)
                if r is not None:
                    probe[fam] = unk_probe(r, train)
            J["unk_probe"] = probe
        J["params"] = params

    # ---- hình
    plt = setup_mpl()
    fig_h1(plt, fams, nb_of, out, fmts)
    fig_h2(plt, fams, out, fmts)
    b1_inv = abs(crf["b1_bilstm_wd"]["invalid_mean"]) if "b1_bilstm_wd" in crf else 1.62
    fig_h3(plt, fams, nb_of, b1_inv, out, fmts)
    if mats:
        span_cnt = Counter(t[2:] for r in train for t in r["tags"] if t.startswith("B-"))
        top = [t for t, _ in span_cnt.most_common(N_TOP_SLOTS)]
        J["h4_top_types"] = top
        fig_h4(plt, {"B1wd (Adam 1e-3)": mats["b1_bilstm_wd"], "B2 XLM-R (AdamW 4e-5, chung mọi tham số)": mats["b2_xlmr"]},
               tags, top, out, fmts)

    # ---- kiểm tra hồi quy (§7 spec; số từ docs/phan_tich_yeu_cau_gv.md §3)
    checks = []
    def chk(name, got, want, tol=0.0):
        ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) else got == want
        checks.append((name, got, want, ok))
    F = J["families"]
    lr_b2 = F["b2_xlmr"]["runs"][0]["lr"]
    chk("B2 s42 Σlr tại best", round(lr_b2["cum_at_best"], 2), 0.32, 0.01)
    chk("B2 s42 Σlr tới hết run", round(lr_b2["cum_at_end"], 2), 0.39, 0.01)
    for fam, want in [("b1_bilstm_wd", (4, 10372)), ("b2_xlmr", (96, 10707)), ("b3_phobert", (118, 10774)),
                      ("g4_b2_sub0.5_noise0.5", (96, 10801))]:
        chk(f"I- không hợp lệ {FAMILIES[fam][0]}", (t2_pred[fam]["invalid_I"], t2_pred[fam]["total_I"]), want)
    chk("best epoch B3 + B", [x["best"] for x in F["g4_b3_noise_q0.5"]["runs"]], [29, 36, 45])
    chk("loss/batch tại best B1wd", round(st.mean(x["loss_b_best"] for x in F["b1_bilstm_wd"]["runs"]), 2), 0.22, 0.005)
    caps = sorted(f"{FAMILIES[f][0]} s{x['seed']}" for f in main_f for x in F[f]["runs"] if x["stop"].startswith("trần"))
    # §3.3 phân tích: 3/6 run (B1wd+B, B3+B) chạm trần. Phát hiện thêm 12/12 khi chạy script: cả 3 seed B1c-wd cũng chạm trần.
    chk("run có augment chạm trần", [c for c in caps if "+" in c], ["B1wd + B s43", "B1wd + B s44", "B3 + B s44"])
    chk("run không augment chạm trần", [c for c in caps if "+" not in c], ["B1c-wd s42", "B1c-wd s43", "B1c-wd s44"])
    for fam, want in [("b1_bilstm_wd", 52.3), ("b2_xlmr", 73.0), ("b3_phobert", 64.4)]:
        chk(f"select ep1 {FAMILIES[fam][0]}", round(100 * st.mean(x["sel"][1] for x in F[fam]["runs"]), 1), want, 0.05)
    if crf:
        chk("B1wd B→I", round(crf["b1_bilstm_wd"]["B_to_I"], 2), 1.30, 0.005)
        chk("B1wd không hợp lệ TB", round(crf["b1_bilstm_wd"]["invalid_mean"], 2), -1.62, 0.005)
        chk("B1wd start→I", round(crf["b1_bilstm_wd"]["start_to_I"], 2), -2.31, 0.005)
        chk("B2 B→I", round(crf["b2_xlmr"]["B_to_I"], 2), 0.04, 0.005)
        chk("B2 không hợp lệ TB", round(crf["b2_xlmr"]["invalid_mean"], 2), -0.06, 0.005)
    for fam in ("b2_xlmr", "b3_phobert", "g4_b2_sub0.5_noise0.5", "g4_b3_noise_q0.5"):
        d = t2_pred[fam]["f1_repaired"] - t2_pred[fam]["f1"]
        checks.append((f"ΔF1 sửa IOB {FAMILIES[fam][0]} ∈ [−0,60; −0,41]", round(d, 2), "[-0.60,-0.41]", -0.60 <= d <= -0.41))
    J["checks"] = [{"name": c[0], "got": c[1], "want": c[2], "ok": c[3]} for c in checks]

    # ---- ghi JSON (tất định: không có thời gian) + markdown
    (ROOT / "docs/training_dynamics.json").write_text(
        json.dumps(J, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    md = [f"# Động học huấn luyện (P0-A) — sinh tự động\n\n"
          f"Sinh bởi `scripts/training_dynamics.py` ngày {time.strftime('%d/%m/%Y %H:%M')}. Spec: "
          f"`docs/spec_p0a_training_dynamics.md`. Chỉ đọc log, config, checkpoint, dự đoán **dev**; không đọc file test. "
          f"Số thô: `docs/training_dynamics.json`. Hình: `{args.out}/`.\n\n"
          f"Run bị loại (dữ liệu khác): {', '.join(excluded) or 'không'}. "
          f"Run 1 seed (grid) chỉ ghi trong JSON: {', '.join(sorted(J['single_seed']))}.\n"]
    md.append("\n## T1. Hội tụ (dev, 3 seed: 42/43/44)\n\n"
              "`select` = trung bình (Intent Acc, Slot F1) trên dev sạch. Loss/batch đo khi dropout bật, trên dữ liệu "
              "đã augment (nếu có); B1 dùng c = 0,5, B2/B3 c = 0,45 → chỉ so trong cùng họ. "
              "Ep 95%/99% = epoch đầu tiên đạt 95%/99% của `select` tốt nhất. Giây/epoch: CPU chạy 3 run song song "
              "(dao động mạnh); log Kaggle không ghi loại GPU.\n\n")
    md.append(md_table(["Họ", "n seed", "Epoch đã chạy", "Best epoch", "Dừng vì", "Loss/batch ep1 → best",
                        "select ep1 / 5 / 10 / best", "Ep 95%", "Ep 99%", "Giây/epoch (trung vị)"], t1))
    if crf:
        md.append(f"\n## T2. CRF: ma trận chuyển (seed {args.probe_seed}) và nhãn I- không hợp lệ (dev, cộng 3 seed)\n\n"
                  "Khởi tạo: uniform(−0,1; 0,1). \"Không hợp lệ\" = chuyển → I-x mà nhãn trước không phải B-x/I-x. "
                  "Sửa IOB = đổi I-x lạc thành B-x, chấm lại Slot F1 strict (trung bình 3 seed).\n\n")
        rows = []
        for fam in main_f:
            if fam in crf and fam in t2_pred:
                c, p = crf[fam], t2_pred[fam]
                rows.append([FAMILIES[fam][0], f"{c['B_to_I']:+.2f}".replace(".", ","), f"{c['I_to_I']:+.2f}".replace(".", ","),
                             f"{c['invalid_mean']:+.2f} / {c['invalid_max']:+.2f}".replace(".", ","),
                             f"{c['start_to_I']:+.2f}".replace(".", ","), vn(c["max_abs"], 2),
                             f"{p['invalid_I']} / {p['total_I']:,}".replace(",", "."),
                             f"{vn(p['f1'], 2)} → {vn(p['f1_repaired'], 2)} ({p['f1_repaired'] - p['f1']:+.2f})".replace(".", ",")])
        md.append(md_table(["Họ", "B-x→I-x", "I-x→I-x", "→I không hợp lệ (TB / max)", "start→I", "max |trans|",
                            "I- không hợp lệ / tổng I-", "Slot F1 → sau sửa IOB (Δ)"], rows))
        md.append("\n## T3. Số tham số (checkpoint seed 42)\n\n"
                  "Embedding = `emb.*` / `enc.embeddings.*`; encoder = BiLSTM (+ char-CNN) hoặc các lớp Transformer + "
                  "pooler; head + CRF = attention pooling, head intent/slot, CRF.\n\n")
        rows = []
        for fam in ("b1_bilstm_wd", "b1c_bilstm_char_wd", "b2_xlmr", "b3_phobert"):
            if fam in params:
                p, d = params[fam], FAMILIES[fam][0]
                secs = [st.median(r["sec"]) for r in fams[fam]]
                rows.append([d, f"{p['total'] / 1e6:.2f}M".replace(".", ","), f"{p['embedding'] / 1e6:.2f}M".replace(".", ","),
                             f"{p['encoder'] / 1e6:.2f}M".replace(".", ","), f"{p['head_crf'] / 1e3:.1f}K".replace(".", ","),
                             f"{100 * p['embedding'] / p['total']:.0f}%", INPUT_UNIT[d],
                             "có" if fam.startswith("b2") or fam.startswith("b3") else "không",
                             f"{st.median(secs):.0f} ({fams[fam][0]['hw']})"])
        md.append(md_table(["Mô hình", "Tổng", "Embedding", "Encoder", "Head + CRF", "% embedding", "Đơn vị đầu vào",
                            "Pretrain", "Giây/epoch"], rows))
    md.append("\n## T4. Lịch LR tại checkpoint được giữ\n\n"
              "Tính lại từ code + config (`get_linear_schedule_with_warmup`, warmup 0, tổng 50 × 421 bước; B1 LR hằng). "
              "Σ lr = tổng LR qua các bước. Với Adam, mỗi bước thường dịch một tham số không quá cỡ lr (xấu nhất ≈ "
              "(1−β1)/√(1−β2)·lr ≈ 3,2·lr), nên Σ lr là thước đo cỡ của quãng đường tối đa một tham số có thể đi.\n\n")
    md.append(md_table(["Họ", "Seed", "Best epoch", "Epoch đã chạy", "LR tại best (% đỉnh)", "Σ lr tới best",
                        "Σ lr tới hết run"], t4))
    if probe:
        md.append("\n## T5. Probe `<unk>` (seed 42)\n\n"
                  "Dựng lại mô hình lúc khởi tạo (`set_seed` rồi dựng như `train.py`), so với checkpoint (fp16). "
                  "Tự kiểm: hàng `<pad>` phải không đổi và > 99% hàng từ vựng phải đổi; nếu không, kết quả bị loại.\n\n")
        rows = []
        for fam, p in probe.items():
            if not p.get("ok"):
                rows.append([FAMILIES[fam][0], "–", "–", "–", "–", "LOẠI: " + p["why"]])
                continue
            rows.append([FAMILIES[fam][0], "có" if p["unk_changed"] else "**không (y nguyên lúc khởi tạo)**",
                         vn(p["unk_l2_change"], 3), vn(p["median_l2_change_vocab"], 3),
                         vn(100 * p["frac_vocab_rows_changed"], 2) + "%", "tự kiểm đạt"])
        md.append(md_table(["Họ", "Vector `<unk>` có đổi?", "‖Δ `<unk>`‖₂", "Trung vị ‖Δ‖₂ các từ khác",
                            "% hàng từ vựng đổi", "Ghi chú"], rows))
    md.append("\n## Kiểm tra hồi quy (so với `docs/phan_tich_yeu_cau_gv.md` §3)\n\n")
    md.append(md_table(["Kiểm tra", "Được", "Mong đợi", "Kết quả"],
                       [[c[0], c[1], c[2], "ĐẠT" if c[3] else "**LỆCH**"] for c in checks]))
    if warns:
        md.append("\n## Cảnh báo\n\n" + "".join(f"- {w}\n" for w in warns))
    (ROOT / "docs/training_dynamics.md").write_text("".join(md), encoding="utf-8")

    bad = [c for c in checks if not c[3]]
    print(f"xong trong {time.time() - t0:.1f}s | kiểm tra: {len(checks) - len(bad)}/{len(checks)} đạt")
    for c in bad:
        print("  LỆCH:", c)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
