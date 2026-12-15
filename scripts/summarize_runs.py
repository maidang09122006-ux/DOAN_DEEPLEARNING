"""Gom metrics.json của các run -> bảng mean ± std theo cấu hình (chỉ dev / dev_nodiac; test chỉ khi có).

Chạy:  python -I -X utf8 scripts/summarize_runs.py [glob_pattern ...]   (mặc định: experiments/runs/*)
In bảng markdown ra stdout.
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
pats = sys.argv[1:] or [str(ROOT / "experiments" / "runs" / "*")]
runs = defaultdict(list)
for pat in pats:
    for d in sorted(glob.glob(pat)):
        p = Path(d) / "metrics.json"
        if not p.exists():
            continue
        name = re.sub(r"_s\d+.*$", "", Path(d).name)
        runs[name].append(json.loads(p.read_text(encoding="utf-8")))


def ms(vals, pct=True):
    v = np.array([x for x in vals if x is not None], dtype=float) * (100 if pct else 1)
    if len(v) == 0:
        return "–"
    return f"{v.mean():.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else "")


def table(split, title):
    print(f"\n### {title}\n")
    print("| Cấu hình | #seed | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | F1 câu seen | F1 câu unseen | Gap |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, rs in sorted(runs.items()):
        rs = [r[split] for r in rs if split in r]
        if not rs:
            continue
        g = lambda k: [r.get(k) for r in rs]  # noqa: E731
        rg = lambda k: [r["recall_by_group"][k] if "recall_by_group" in r else None for r in rs]  # noqa: E731
        print(f"| {name} | {len(rs)} | {ms(g('intent_acc'))} | {ms(g('slot_f1'))} | {ms(g('utt_acc'))} | "
              f"{ms(rg('seen'))} | {ms(rg('partial'))} | {ms(rg('new'))} | {ms(g('f1_utt_all_seen'))} | "
              f"{ms(g('f1_utt_has_unseen'))} | {ms(g('gap_seen_minus_unseen'))} |")


table("dev", "Dev (sạch)")
table("dev_nodiac", "Dev bỏ dấu (mô hình học trên dữ liệu sạch)")
if any("test" in r for rs in runs.values() for r in rs):
    table("test", "Test (chỉ các cấu hình có eval_test: true, ví dụ reproduction PhoATIS)")

print("\n### Slot F1 theo miền và theo số slot/câu (dev)\n")
print("| Cấu hình | smarthome | assistant | 1 slot | 2 slot | 3+ slot |")
print("|---|---|---|---|---|---|")
for name, rs in sorted(runs.items()):
    rs = [r["dev"] for r in rs if "dev" in r and "slot_f1_by_domain" in r["dev"]]
    if not rs:
        continue
    d = lambda k: [r["slot_f1_by_domain"].get(k) for r in rs]  # noqa: E731
    n = lambda k: [r["slot_f1_by_nslots"].get(k) for r in rs]  # noqa: E731
    print(f"| {name} | {ms(d('smarthome'))} | {ms(d('assistant'))} | {ms(n('1'))} | {ms(n('2'))} | {ms(n('3+'))} |")
