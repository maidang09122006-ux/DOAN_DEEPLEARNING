"""GĐ3 §2: chấm TEST một lần (test unlock cho các cấu hình baseline, đã duyệt Q1) từ pred_test.jsonl đã lưu.

Chạy:  python -I -X utf8 scripts/diag_groups.py
Đọc mọi run baseline VN-SLU (experiments/runs/* và experiments/kaggle/*/unz/runs/*), không chạy lại mô hình.
Output: docs/gd3_test.json (mean ± std theo cấu hình) và in bảng markdown.
Hai biến thể: toàn bộ 2.401 câu test, và loại 7 câu bị gắn cờ broken_annotation.
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import load_dataset, read_jsonl  # noqa: E402
from slu.metrics import build_value_index, evaluate, vnslu_domain  # noqa: E402

BASELINES = ["b0_classic", "b1_bilstm", "b1c_bilstm_char", "b1_bilstm_p10", "b1_bilstm_wd", "b1c_bilstm_char_wd",
             "b2_xlmr", "b3_phobert"]
d = load_dataset("vnslu")
train, test = d["train"], d["test"]
vidx = build_value_index(train)
gold = {r["id"]: r for r in test}

runs = defaultdict(list)
for p in sorted(glob.glob(str(ROOT / "experiments/runs/*/pred_test.jsonl"))
                + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/pred_test.jsonl"))):
    name = re.sub(r"_s\d+.*$", "", Path(p).parent.name)
    if name in BASELINES and "smoke" not in p:
        runs[name].append(p)

res = {}
for name in BASELINES:
    if name not in runs:
        continue
    per = {"all": [], "clean": []}
    for p in runs[name]:
        P = {x["id"]: x for x in read_jsonl(p)}
        for var, rows in [("all", test), ("clean", [r for r in test if not r.get("flags")])]:
            per[var].append(evaluate(rows, [P[r["id"]]["pred_tags"] for r in rows],
                                     [P[r["id"]]["pred_intent"] for r in rows], value_index=vidx, domain_fn=vnslu_domain))
    res[name] = {"n_runs": len(runs[name]), "runs": [Path(p).parent.name for p in runs[name]], **per}

(ROOT / "docs" / "gd3_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def ms(v):
    v = np.array([x for x in v if x is not None], float) * 100
    return f"{v.mean():.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else "")


print("| Cấu hình | #seed | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | F1 câu seen | F1 câu unseen | Gap | Slot F1 nhà TM | Slot F1 trợ lý | Slot F1 (bỏ 7 câu lỗi) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for name, r in res.items():
    a = r["all"]
    g = lambda k: [x[k] for x in a]  # noqa: E731
    rg = lambda k: [x["recall_by_group"][k] for x in a]  # noqa: E731
    dm = lambda k: [x["slot_f1_by_domain"][k] for x in a]  # noqa: E731
    print(f"| {name} | {r['n_runs']} | {ms(g('intent_acc'))} | {ms(g('slot_f1'))} | {ms(g('utt_acc'))} | {ms(rg('seen'))} | "
          f"{ms(rg('partial'))} | {ms(rg('new'))} | {ms(g('f1_utt_all_seen'))} | {ms(g('f1_utt_has_unseen'))} | "
          f"{ms(g('gap_seen_minus_unseen'))} | {ms(dm('smarthome'))} | {ms(dm('assistant'))} | "
          f"{ms([x['slot_f1'] for x in r['clean']])} |")
