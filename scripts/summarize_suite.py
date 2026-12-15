"""GĐ3: gom suite.json của các run -> bảng mean ± std theo cấu hình (dev, các tập nhiễu/phản thực tế).

Chạy:  python -I -X utf8 scripts/summarize_suite.py
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["b0_classic", "b1_bilstm", "b1_bilstm_p10", "b1_bilstm_wd", "b1c_bilstm_char", "b1c_bilstm_char_wd",
         "b2_xlmr", "b3_phobert"]
runs = defaultdict(list)
for p in sorted(glob.glob(str(ROOT / "experiments/runs/*/suite.json")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/suite.json"))):
    runs[re.sub(r"_s\d+.*$", "", Path(p).parent.name)].append(json.loads(Path(p).read_text(encoding="utf-8")))


def ms(v):
    v = np.array([x for x in v if x is not None], float) * 100
    return f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "")


def table(title, sets, key="slot_f1", cols=None):
    print(f"\n### {title}\n")
    print("| Cấu hình | " + " | ".join(cols or sets) + " |")
    print("|---|" + "---|" * len(cols or sets))
    for n in ORDER:
        if n in runs:
            print(f"| {n} | " + " | ".join(ms([r["sets"][s][key] for r in runs[n]]) for s in sets) + " |")


NOISE = ["orig", "nodiac_0.1", "nodiac_0.3", "nodiac_0.5", "nodiac_1.0", "telex_0.1", "telex_0.3", "telex_0.5",
         "abbrev_0.1", "abbrev_0.3", "abbrev_0.5", "mixed_0.1", "mixed_0.3", "mixed_0.5"]
table("Slot F1 (dev) theo loại và mức nhiễu", NOISE)
table("Intent Acc (dev) theo loại và mức nhiễu", NOISE, "intent_acc")

print("\n### Value swap / mask (dev). cf_recall = recall trên đúng các span bị thay/che\n")
print("| Cấu hình | recall span, câu gốc | recall: swap-seen | recall: swap-unseen | chênh seen−unseen | Slot F1: swap-seen | Slot F1: swap-unseen | recall: mask | recall span, câu gốc (mask) |")
print("|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    if n not in runs:
        continue
    S = lambda s, k: [r["sets"][s][k] for r in runs[n]]  # noqa: E731
    d = [a - b for a, b in zip(S("swap_seen", "cf_recall"), S("swap_unseen", "cf_recall"))]
    print(f"| {n} | {ms(S('swap_unseen', 'cf_orig_recall'))} | {ms(S('swap_seen', 'cf_recall'))} | {ms(S('swap_unseen', 'cf_recall'))} | "
          f"{ms(d)} | {ms(S('swap_seen', 'slot_f1'))} | {ms(S('swap_unseen', 'slot_f1'))} | {ms(S('mask', 'cf_recall'))} | {ms(S('mask', 'cf_orig_recall'))} |")

print("\n### Thống kê tách từ PhoBERT (dev, mọi lần chấm cộng dồn)\n")
for r in runs.get("b3_phobert", []):
    print(r["run"][:24], r["seg_stats"])
rep = json.loads((ROOT / "data/processed/vnslu/eval_sets/dev/sets_report.json").read_text(encoding="utf-8"))
print("\n### Tỉ lệ token thực sự bị đổi\n")
print(", ".join(f"{k}: {v['changed_frac']*100:.1f}%" for k, v in rep["sets"].items() if "changed_frac" in v))
