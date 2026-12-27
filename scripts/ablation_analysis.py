"""Phân tích các ablation cuối trên dev (docs/spec_ablation_cuoi.md §3, §8, §9). Không đọc file test nào.

Chạy:  python -I -X utf8 scripts/ablation_analysis.py              -> kết quả §7
       python -I -X utf8 scripts/ablation_analysis.py --pick_grid  -> in tên cấu hình Transformer nhỏ thắng lưới (seed 42)
       python -I -X utf8 scripts/ablation_analysis.py --edge       -> §8, kiểm tra learning rate (khóa "edge")
       python -I -X utf8 scripts/ablation_analysis.py --r4         -> §9, học chung và tách riêng trên mô hình cuối (khóa "r4_joint")
Cả ba phần ghi vào docs/ablation_cuoi.json, mỗi phần chỉ thay các khóa của mình.
"""
import argparse
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import read_jsonl  # noqa: E402
from slu.metrics import strict_spans  # noqa: E402

B, SEED, ALPHA = 10_000, 2024, 0.05
SEEDS = (42, 43, 44)
GRID = ["abl_tf_lr0.001_l2", "abl_tf_lr0.0003_l2", "abl_tf_lr0.001_l4", "abl_tf_lr0.0003_l4"]
EDGE = {"b1_bilstm_wd": ["edge_b1wd_lr0.002", "edge_b1wd_sched"],          # mốc ở §7 -> các lượt thử ở §8
        "abl_tf_lr0.0003_l2": ["edge_tf_lr0.0001_l2", "edge_tf_sched_lr0.001", "edge_tf_sched_lr0.0003"]}
SAME_SCHED = ("edge_b1wd_sched", "edge_tf_sched_lr0.001")                  # hai mô hình cùng lịch LR, cùng LR đỉnh
OUT = ROOT / "docs/ablation_cuoi.json"


def run_dir(cfg, seed):
    """Run hoàn chỉnh DUY NHẤT của (cấu hình, seed); có hai run trở lên thì báo lỗi thay vì tự chọn."""
    ps = [Path(p) for r in ("experiments/runs/*", "experiments/kaggle/*/unz/runs/*") for p in glob.glob(str(ROOT / r))]
    ps = [p for p in ps if re.fullmatch(re.escape(cfg) + rf"_s{seed}_\d{{4}}-\d{{6}}", p.name) and (p / "metrics.json").exists()
          and (p / "pred_dev.jsonl").exists()]                    # metrics.json chỉ được ghi khi run chạy hết
    if len(ps) != 1:
        raise SystemExit(f"{cfg} seed {seed}: tìm thấy {len(ps)} run hoàn chỉnh, cần đúng 1")
    return ps[0]


def dev_metrics(d):
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))["dev"]


def pick_grid():
    return max(GRID, key=lambda c: dev_metrics(run_dir(c, 42))["mean_intent_slot"])


DEV = read_jsonl(ROOT / "data/processed/vnslu/dev.jsonl")
GOLD = [set(strict_spans(r["tags"])) for r in DEV]


def stats(intent_dir, slot_dir):
    """Mỗi câu dev: [intent đúng, span trúng, span dự đoán, span gold, cả câu đúng, số nhãn I- sai luật, số nhãn I-]."""
    pi, ps = read_jsonl(intent_dir / "pred_dev.jsonl"), read_jsonl(slot_dir / "pred_dev.jsonl")
    assert [p["id"] for p in pi] == [p["id"] for p in ps] == [r["id"] for r in DEV]
    out = np.zeros((len(DEV), 7))
    for i, (r, g, a, b) in enumerate(zip(DEV, GOLD, pi, ps)):
        tags, q = b["pred_tags"], set(strict_spans(b["pred_tags"]))
        ok = a["pred_intent"] == r["intent"]
        bad = sum(t.startswith("I-") and (j == 0 or tags[j - 1][2:] != t[2:]) for j, t in enumerate(tags))
        out[i] = ok, len(g & q), len(q), len(g), ok and q == g, bad, sum(t.startswith("I-") for t in tags)
    return out


def score(a, metric):
    """a: (..., 7) đã cộng theo câu."""
    if metric == "slot_f1":
        return 2 * a[..., 1] / np.maximum(a[..., 2] + a[..., 3], 1)
    return a[..., {"intent_acc": 0, "utt_acc": 4}[metric]] / len(DEV)


def compare(x, y, metric):
    """Paired bootstrap theo câu, hiệu x - y, trung bình 3 seed, hai phía."""
    rng, n, diffs = np.random.default_rng(SEED), len(DEV), []
    for _ in range(B // 500):
        cnt = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(500)]).astype(float)
        dx, dy = (score(np.einsum("bn,snk->bsk", cnt, a), metric).mean(1) for a in (x, y))
        diffs.append(dx - dy)
    d = np.concatenate(diffs)
    obs = score(x.sum(1), metric).mean() - score(y.sum(1), metric).mean()
    p = min(1.0, 2 * max(min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
    return {"diff": 100 * float(obs), "ci95": [100 * float(v) for v in np.percentile(d, [2.5, 97.5])], "p": float(p)}


def holm(rows):
    order, prev = sorted(rows, key=lambda r: r["p"]), 0.0
    for i, r in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - i) * r["p"]))
        r["p_holm"], r["significant"] = prev, prev < ALPHA


def load(cfg_i, cfg_s=None):
    """(3 seed, câu dev, 7) của một cấu hình, hoặc của hai mô hình tách riêng: intent lấy từ cfg_i, slot lấy từ cfg_s."""
    dirs = [(run_dir(cfg_i, s), run_dir(cfg_s or cfg_i, s)) for s in SEEDS]
    a = np.stack([stats(i, s) for i, s in dirs])
    for (i, s), t in zip(dirs, a.sum(1)):                         # số tính lại phải khớp metrics.json của run
        assert abs(score(t, "intent_acc") - dev_metrics(i)["intent_acc"]) < 1e-9
        assert abs(score(t, "slot_f1") - dev_metrics(s)["slot_f1"]) < 1e-9
    return a, [[i.name, s.name] for i, s in dirs]


def summary(name, a, runs):
    tot = a.sum(1)
    r = {m: [100 * float(v) for v in score(tot, m)] for m in ("intent_acc", "slot_f1", "utt_acc")}
    print(f"{name:24s}", " | ".join(f"{m} {st.mean(v):.2f} ± {st.stdev(v):.2f}" for m, v in r.items()),
          f"| I- sai luật {int(tot[:, 5].sum())}/{int(tot[:, 6].sum())}")
    return {**r, "illegal_I": [int(v) for v in tot[:, 5]], "n_I": [int(v) for v in tot[:, 6]], "runs": runs}


def show(rows):
    for r in rows:
        print(f"{r.get('id', '--'):3s}{r['label']:44s}{r['metric']:11s}{r['diff']:+6.2f} [{r['ci95'][0]:+.2f}; {r['ci95'][1]:+.2f}]"
              + (f"  p Holm {r['p_holm']:.4f} {'có ý nghĩa' if r['significant'] else 'chưa phân biệt được'}" if "id" in r else ""))


def save(**kw):
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, **kw}, ensure_ascii=False, indent=1), encoding="utf-8")


def edge_check():
    """Luật §8.1: mỗi mô hình lấy cấu hình có điểm chọn cao nhất ở seed 42 (hòa thì giữ mốc), rồi tính lại với đủ 3 seed."""
    res = {"select_s42": {}, "best": {}, "systems": {}, "rows": []}
    for base, tries in EDGE.items():
        sc = {c: 100 * dev_metrics(run_dir(c, 42))["mean_intent_slot"] for c in (base, *tries)}
        res["select_s42"].update(sc)
        res["best"][base] = max(sc, key=sc.get)
        print("  ".join(f"{c} {v:.2f}" for c, v in sc.items()), "->", res["best"][base])
    b, t = res["best"].values()
    A = {}
    for c in dict.fromkeys((*EDGE, b, t, *SAME_SCHED, "b2_xlmr")):
        A[c], runs = load(c)
        res["systems"][c] = summary(c, A[c], runs)
    for label, x, y in [("BiLSTM tốt nhất − Transformer nhỏ tốt nhất", b, t), ("XLM-R − Transformer nhỏ tốt nhất", "b2_xlmr", t),
                        ("XLM-R − BiLSTM tốt nhất", "b2_xlmr", b), ("cùng lịch LR: BiLSTM − Transformer nhỏ", *SAME_SCHED),
                        ("Transformer nhỏ: tốt nhất − mốc §7", t, "abl_tf_lr0.0003_l2"), ("BiLSTM: tốt nhất − mốc §7", b, "b1_bilstm_wd")]:
        if x != y:
            res["rows"].append({"label": label, "metric": "slot_f1", "x": x, "y": y, **compare(A[x], A[y], "slot_f1")})
    show(res["rows"])
    save(edge=res)


def joint_vs_split(joint, intent_only, slot_only, ids):
    """Học chung − tách riêng: Intent Acc và Slot F1, Holm trên đúng hai so sánh này."""
    (J, rj), (T, rt) = load(joint), load(intent_only, slot_only)
    res = {"systems": {"học chung": summary("học chung", J, rj), "tách riêng": summary("tách riêng", T, rt)},
           "primary": [{"id": k, "label": "joint − tách riêng", "metric": m, **compare(J, T, m)}
                       for k, m in zip(ids, ("intent_acc", "slot_f1"))]}
    holm(res["primary"])
    res["secondary"] = [{"label": "joint − tách riêng", "metric": "utt_acc", **compare(J, T, "utt_acc")}]
    show(res["primary"] + res["secondary"])
    return res


def main():
    tf = pick_grid()
    systems = {"Joint (B1wd)": ("b1_bilstm_wd",) * 2, "Tách riêng": ("abl_b1wd_intent_only", "abl_b1wd_slot_only"),
               "B1wd không CRF": ("abl_b1wd_nocrf",) * 2, "Transformer nhỏ": (tf,) * 2, "XLM-R (B2)": ("b2_xlmr",) * 2}
    S, res = {}, {"grid": {c: {k: 100 * dev_metrics(run_dir(c, 42))[k] for k in ("intent_acc", "slot_f1", "mean_intent_slot")}
                           for c in GRID}, "grid_best": tf, "systems": {}, "primary": [], "secondary": []}
    print("lưới (seed 42):", json.dumps(res["grid"], ensure_ascii=False), "->", tf)
    for name, (ci, cs) in systems.items():
        S[name], runs = load(ci, cs)
        res["systems"][name] = summary(name, S[name], runs)
    J, T, N, F, X = (S[k] for k in systems)
    for key, label, x, y, m in [("P1", "joint − tách riêng", J, T, "intent_acc"), ("P2", "joint − tách riêng", J, T, "slot_f1"),
                                ("P3", "có CRF − không CRF", J, N, "slot_f1"),
                                ("P4", "BiLSTM − Transformer nhỏ", J, F, "slot_f1"),
                                ("P5", "XLM-R − Transformer nhỏ", X, F, "slot_f1")]:
        res["primary"].append({"id": key, "label": label, "metric": m, **compare(x, y, m)})
    holm(res["primary"])
    for label, x, y, m in [("joint − tách riêng", J, T, "utt_acc"), ("có CRF − không CRF", J, N, "intent_acc"),
                           ("có CRF − không CRF", J, N, "utt_acc"), ("BiLSTM − Transformer nhỏ", J, F, "intent_acc"),
                           ("BiLSTM − Transformer nhỏ", J, F, "utt_acc"), ("XLM-R − Transformer nhỏ", X, F, "intent_acc"),
                           ("XLM-R − BiLSTM", X, J, "slot_f1")]:
        res["secondary"].append({"label": label, "metric": m, **compare(x, y, m)})
    show(res["primary"] + res["secondary"])
    save(**res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick_grid", action="store_true")
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--r4", action="store_true")
    a = ap.parse_args()
    if a.pick_grid:
        print(pick_grid())
    elif a.edge:
        edge_check()
    elif a.r4:
        save(r4_joint=joint_vs_split("p04_r4", "abl_r4_intent_only", "abl_r4_slot_only", ("P6", "P7")))
    else:
        main()
