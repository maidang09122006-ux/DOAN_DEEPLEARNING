"""Recall trên span bị thay ở swap_seen / swap_unseen, CHUẨN HÓA THEO ĐỘ DÀI (cách làm ở rà soát GĐ3, gd3_results §rà soát 10/12).

Recall theo nhóm độ dài giá trị (1, 2, 3, >=4 âm tiết), lấy trung bình có trọng số theo phân bố độ dài của swap_seen.
Dùng cho chỉ số chọn A-sub / A-mask ở GĐ4 (gd4_spec §3.3) và ngưỡng thành công A (§6).

Chạy:  python -I -X utf8 scripts/swap_lennorm.py <run_dir> [<run_dir> ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import read_jsonl  # noqa: E402
from slu.metrics import strict_spans  # noqa: E402

SETS = ROOT / "data/processed/vnslu/eval_sets/dev"


def bucket(n):
    return min(n, 4)


def per_bucket(run, name):
    rows = {r["id"]: r for r in read_jsonl(SETS / f"{name}.jsonl")}
    hit, tot = Counter(), Counter()
    for p in read_jsonl(Path(run) / "suite_preds" / f"{name}.jsonl"):
        ps = set(strict_spans(p["pred_tags"]))
        for t, a, b in rows[p["id"]]["cf_spans"]:
            k = bucket(b - a)
            tot[k] += 1
            hit[k] += (t, a, b) in ps
    return hit, tot


def lennorm(run):
    hs, ts = per_bucket(run, "swap_seen")
    hu, tu = per_bucket(run, "swap_unseen")
    w = {k: ts[k] / sum(ts.values()) for k in ts}
    seen = sum(w[k] * hs[k] / ts[k] for k in w)
    unseen = sum(w[k] * hu[k] / tu[k] for k in w if tu[k])
    return {"seen_raw": sum(hs.values()) / sum(ts.values()), "unseen_raw": sum(hu.values()) / sum(tu.values()),
            "seen_ln": seen, "unseen_ln": unseen, "gap_ln": seen - unseen}


if __name__ == "__main__":
    for run in sys.argv[1:]:
        m = lennorm(run)
        print(f"{Path(run).name[:40]:40s} " + "  ".join(f"{k} {100*v:5.1f}" for k, v in m.items()))
