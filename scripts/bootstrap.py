"""GĐ3 §7: paired bootstrap theo câu (Dror et al. 2018), 10.000 lần lấy mẫu lại.

Mỗi lần lấy mẫu: cùng một bộ chỉ số câu cho cả hai phía; metric tính cho TỪNG seed rồi lấy trung bình
qua seed của mỗi phía; hiệu = A - B. Báo hiệu quan sát, khoảng tin cậy 95% (percentile), và p một phía
(tỉ lệ mẫu có hiệu <= 0, khi hiệu quan sát > 0; ngược lại thì >= 0).

Dùng suite_preds/<tập>.jsonl do eval_suite.py ghi. Ghép câu theo orig_id (hoặc id) để hai tập khác nhau
(ví dụ swap_seen và swap_unseen) vẫn bắt cặp đúng câu gốc.

Chạy:  python -I -X utf8 scripts/bootstrap.py     -> docs/gd3_bootstrap.json + bảng markdown
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import read_jsonl  # noqa: E402
from slu.metrics import strict_spans  # noqa: E402

SETS = ROOT / "data" / "processed" / "vnslu" / "eval_sets" / "dev"
B, SEED = 10_000, 2024


def run_dirs(cfg):
    ps = glob.glob(str(ROOT / "experiments/runs/*/suite.json")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/suite.json"))
    return sorted(str(Path(p).parent) for p in ps if re.sub(r"_s\d+.*$", "", Path(p).parent.name) == cfg)


def sent_stats(run, set_name, metric):
    """Trả {khóa_câu: vector thống kê} cho một run trên một tập."""
    rows = read_jsonl(SETS / f"{set_name}.jsonl")
    preds = read_jsonl(Path(run) / "suite_preds" / f"{set_name}.jsonl")
    out = {}
    for r, p in zip(rows, preds):
        assert r["id"] == p["id"]
        key = r.get("orig_id", r["id"])
        if metric == "slot_f1":
            g, q = set(strict_spans(r["tags"])), set(strict_spans(p["pred_tags"]))
            out[key] = (len(g & q), len(q), len(g))
        elif metric == "cf_recall":
            q = set(strict_spans(p["pred_tags"]))
            cs = [tuple(s) for s in r["cf_spans"]]
            out[key] = (sum(s in q for s in cs), len(cs))
        elif metric == "intent_acc":
            out[key] = (float(p["pred_intent"] == r["intent"]),)
    return out


def score(arr, metric):
    """arr: (..., n_stat) đã cộng dồn theo câu -> metric."""
    if metric == "slot_f1":
        tp, npred, ngold = arr[..., 0], arr[..., 1], arr[..., 2]
        return 2 * tp / np.maximum(npred + ngold, 1)
    if metric == "cf_recall":
        return arr[..., 0] / np.maximum(arr[..., 1], 1)
    return arr[..., 0]


def compare(side_a, side_b, metric):
    """side = (cấu hình, tập). Trả dict kết quả."""
    A = [sent_stats(r, side_a[1], metric) for r in run_dirs(side_a[0])]
    Bs = [sent_stats(r, side_b[1], metric) for r in run_dirs(side_b[0])]
    if not A or not Bs:
        return None
    keys = sorted(set.intersection(*[set(x) for x in A + Bs]))
    a = np.array([[x[k] for k in keys] for x in A], float)        # (seed, câu, stat)
    b = np.array([[x[k] for k in keys] for x in Bs], float)
    if metric == "intent_acc":
        obs = a[..., 0].mean(1).mean() - b[..., 0].mean(1).mean()
    else:
        obs = score(a.sum(1), metric).mean() - score(b.sum(1), metric).mean()
    rng = np.random.default_rng(SEED)
    n, diffs = len(keys), []
    for _ in range(B // 500):
        idx = rng.integers(0, n, size=(500, n))
        cnt = np.zeros((500, n))
        np.add.at(cnt, (np.arange(500)[:, None], idx), 1)            # số lần mỗi câu được chọn
        sa = np.einsum("bn,snk->sbk", cnt, a)                         # (seed, mẫu, stat)
        sb = np.einsum("bn,snk->sbk", cnt, b)
        if metric == "intent_acc":
            da, db = sa[..., 0] / n, sb[..., 0] / n
        else:
            da, db = score(sa, metric), score(sb, metric)
        diffs.append(da.mean(0) - db.mean(0))
    diffs = np.concatenate(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float((diffs <= 0).mean() if obs > 0 else (diffs >= 0).mean())
    return {"A": list(side_a), "B": list(side_b), "metric": metric, "n_sent": n, "seeds": [len(A), len(Bs)],
            "diff": float(obs), "ci95": [float(lo), float(hi)], "p_one_sided": p, "significant": bool(lo > 0 or hi < 0)}


COMPARISONS = [
    # (A, B, metric) — hiệu = A - B
    (("b1c_bilstm_char", "orig"), ("b1_bilstm", "orig"), "slot_f1"),
    (("b2_xlmr", "orig"), ("b3_phobert", "orig"), "slot_f1"),
    (("b2_xlmr", "orig"), ("b1c_bilstm_char", "orig"), "slot_f1"),
    (("b3_phobert", "orig"), ("b2_xlmr", "orig"), "intent_acc"),
    (("b1_bilstm_wd", "orig"), ("b1_bilstm_p10", "orig"), "slot_f1"),
    (("b1c_bilstm_char_wd", "orig"), ("b1_bilstm_wd", "orig"), "slot_f1"),
    (("b1_bilstm_wd", "nodiac_0.3"), ("b1_bilstm_p10", "nodiac_0.3"), "slot_f1"),
    (("b1c_bilstm_char_wd", "nodiac_0.3"), ("b1_bilstm_wd", "nodiac_0.3"), "slot_f1"),
] + [((m, "swap_seen"), (m, "swap_unseen"), "cf_recall")
     for m in ["b0_classic", "b1_bilstm", "b1c_bilstm_char", "b1_bilstm_wd", "b1c_bilstm_char_wd", "b2_xlmr", "b3_phobert"]]

if __name__ == "__main__":
    out = []
    print("| A | B | metric | #câu | hiệu (A−B) | KTC 95% | p một phía | có ý nghĩa |")
    print("|---|---|---|---|---|---|---|---|")
    for a, b, m in COMPARISONS:
        r = compare(a, b, m)
        if r is None:
            continue
        out.append(r)
        print(f"| {a[0]}:{a[1]} | {b[0]}:{b[1]} | {m} | {r['n_sent']} | {100*r['diff']:+.2f} | "
              f"[{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] | {r['p_one_sided']:.4f} | {'có' if r['significant'] else 'không'} |",
              flush=True)
    if len(out) < len(COMPARISONS):
        raise SystemExit(f"chỉ có {len(out)}/{len(COMPARISONS)} so sánh (thiếu run): giữ nguyên docs/gd3_bootstrap.json")
    (ROOT / "docs" / "gd3_bootstrap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
