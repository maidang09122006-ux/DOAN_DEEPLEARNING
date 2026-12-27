"""Gộp 3 seed bằng bỏ phiếu, chỉ trên DEV: lấy thêm được bao nhiêu nếu chấp nhận chạy 3 mô hình?

Slot: giữ span được ít nhất 2/3 seed dự đoán giống hệt (đúng loại và cả hai biên). Hai span được giữ không bao giờ
chồng nhau, vì chúng phải cùng có mặt ở ít nhất một seed. Intent: lấy đa số, hòa thì theo seed 42.
KTC 95% từ paired bootstrap theo câu của ablation_analysis.py (10.000 lần); phía "một mô hình" lấy trung bình 3 seed.

Chạy:  python -I -X utf8 scripts/seed_vote_dev.py [cfg ...]
"""
import glob
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from ablation_analysis import DEV, GOLD, SEEDS, compare, score  # noqa: E402
from slu.data import read_jsonl  # noqa: E402
from slu.metrics import strict_spans  # noqa: E402


def preds(cfg, seed):
    ps = [Path(p) for r in ("experiments/runs/*", "experiments/kaggle/*/unz/runs/*") for p in glob.glob(str(ROOT / r))]
    ps = [p for p in ps if re.fullmatch(re.escape(cfg) + rf"_s{seed}_\d{{4}}-\d{{6}}", p.name) and (p / "pred_dev.jsonl").exists()]
    assert len(ps) == 1, f"{cfg} seed {seed}: {len(ps)} run"
    rows = read_jsonl(ps[0] / "pred_dev.jsonl")
    assert [r["id"] for r in rows] == [r["id"] for r in DEV]
    return [(r["pred_intent"], frozenset(strict_spans(r["pred_tags"]))) for r in rows]


def table(pred):
    """Cùng bố cục cột với ablation_analysis.stats; hai cột nhãn I- không dùng nên để 0."""
    out = np.zeros((len(DEV), 7))
    for i, (r, g, (intent, q)) in enumerate(zip(DEV, GOLD, pred)):
        ok = intent == r["intent"]
        out[i, :5] = ok, len(g & q), len(q), len(g), ok and q == g
    return out


def vote(runs):
    out = []
    for three in zip(*runs):
        spans = Counter(s for _, q in three for s in q)
        out.append((Counter(i for i, _ in three).most_common(1)[0][0], frozenset(s for s, c in spans.items() if c >= 2)))
    return out


def main():
    print("| Mô hình | độ đo | 1 mô hình (3 seed) | bỏ phiếu 3 seed | hiệu [KTC 95%] |\n|---|---|---|---|---|")
    for cfg in sys.argv[1:] or ["b1_bilstm_wd", "b2_xlmr", "p04_r4"]:
        runs = [preds(cfg, s) for s in SEEDS]
        one, v = np.stack([table(r) for r in runs]), table(vote(runs))[None]
        for m in ("intent_acc", "slot_f1", "utt_acc"):
            a, d = [100 * float(x) for x in score(one.sum(1), m)], compare(v, one, m)
            print(f"| {cfg} | {m} | {st.mean(a):.2f} ± {st.stdev(a):.2f} | {100 * float(score(v.sum(1), m)[0]):.2f} "
                  f"| {d['diff']:+.2f} [{d['ci95'][0]:+.2f}; {d['ci95'][1]:+.2f}] |")


if __name__ == "__main__":
    main()
