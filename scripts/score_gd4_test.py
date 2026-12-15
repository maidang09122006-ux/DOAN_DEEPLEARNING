"""GĐ4 §8: chấm TEST đúng MỘT LẦN cho các cấu hình cuối (đã khóa trên dev). Đọc dự đoán đã lưu, không chạy lại mô hình.

Cấu hình: B2/B3/B1wd gốc, gốc + sửa-trước (restore-then-parse), +B (nhiễu q0.5), B2+A (thay giá trị p0.5), B2+A+B.
Tập: orig; nhiễu tự sinh (mixed_0.3, nodiac_1.0, telex_0.3, abbrev_0.3); nhiễu theo ViLexNorm (vilex_1x, vilex_3x);
swap_seen, swap_unseen (recall span bị thay, có bản chuẩn hóa độ dài).
Output: docs/gd4_test.json, docs/gd4_test_table.md.   Chạy: python -I -X utf8 scripts/score_gd4_test.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import load_dataset, read_jsonl  # noqa: E402
from slu.metrics import build_value_index, evaluate, strict_spans, vnslu_domain  # noqa: E402

SETS_DIR = ROOT / "data/processed/vnslu/eval_sets/test"
NOISE = ["mixed_0.3", "nodiac_1.0", "telex_0.3", "abbrev_0.3", "vilex_1x", "vilex_3x"]
CONFIGS = [  # (nhãn, tiền tố run, thư mục dự đoán)
    ("B2 gốc", "b2_xlmr", "suite_preds_test"), ("B2 gốc + sửa trước", "b2_xlmr", "suite_preds_test_norm"),
    ("B2 + B (nhiễu)", "g4_b2_noise_q0.5", "suite_preds_test"), ("B2 + A (thay giá trị)", "g4_b2_sub_p0.5", "suite_preds_test"),
    ("B2 + A + B", "g4_b2_sub0.5_noise0.5", "suite_preds_test"),
    ("B3 gốc", "b3_phobert", "suite_preds_test"), ("B3 gốc + sửa trước", "b3_phobert", "suite_preds_test_norm"),
    ("B3 + B", "g4_b3_noise_q0.5", "suite_preds_test"),
    ("B1wd gốc", "b1_bilstm_wd", "suite_preds_test"), ("B1wd gốc + sửa trước", "b1_bilstm_wd", "suite_preds_test_norm"),
    ("B1wd + B", "g4_b1wd_noise_q0.5", "suite_preds_test"),
]
d = load_dataset("vnslu")
train, test = d["train"], d["test"]
vidx = build_value_index(train)
clean_tok = {r["id"]: r["tokens"] for r in test}
sets = {p.stem: read_jsonl(p) for p in SETS_DIR.glob("*.jsonl")}
BK = 4
cnt = np.zeros(BK)
for r in sets["swap_seen"]:
    for t, a, b in r["cf_spans"]:
        cnt[min(b - a, BK) - 1] += 1
W = cnt / cnt.sum()


def cf_recalls(rows, preds):
    hit, tot = np.zeros(BK), np.zeros(BK)
    for r in rows:
        q = set(strict_spans(preds[r["id"]]["pred_tags"]))
        for t, a, b in r["cf_spans"]:
            k = min(b - a, BK) - 1
            tot[k] += 1
            hit[k] += (t, a, b) in q
    return float(hit.sum() / tot.sum()), float((W * hit / np.maximum(tot, 1)).sum())


def runs_of(prefix, sub):
    ps = glob.glob(str(ROOT / "experiments/runs/*/")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/"))
    return sorted(p for p in ps if re.sub(r"_s\d+.*$", "", Path(p.rstrip("/\\")).name) == prefix and (Path(p) / sub).exists())


res = {}
for label, prefix, sub in CONFIGS:
    dirs = runs_of(prefix, sub)
    per = []
    for rd in dirs:
        out = {}
        for name in ["orig"] + NOISE + (["swap_seen", "swap_unseen"] if sub == "suite_preds_test" else []):
            f = Path(rd) / sub / f"{name}.jsonl"
            if not f.exists():
                continue
            rows = sets[name]
            P = {x["id"]: x for x in read_jsonl(f)}
            if name.startswith("swap"):
                raw, ln = cf_recalls(rows, P)
                out[name] = {"cf_recall": raw, "cf_recall_ln": ln}
                continue
            kw = dict(value_index=vidx, domain_fn=vnslu_domain)
            if name != "orig":
                kw["group_tokens"] = [clean_tok[r["id"]] for r in rows]
            out[name] = evaluate(rows, [P[r["id"]]["pred_tags"] for r in rows], [P[r["id"]]["pred_intent"] for r in rows], **kw)
        per.append(out)
    res[label] = {"n_runs": len(dirs), "runs": [Path(x.rstrip("/\\")).name for x in dirs], "per_seed": per}
(ROOT / "docs/gd4_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def ms(vals):
    v = np.array([x for x in vals if x is not None], float) * 100
    if not len(v):
        return "n/a"
    return f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "") + ("" if len(v) == 3 else f" (n={len(v)})")


g = lambda r, s, k: [x[s][k] for x in r["per_seed"] if s in x]  # noqa: E731
lines = ["Slot F1 trên TEST (mean ± std qua seed), trừ cột Intent.", "",
         "| Cấu hình | seed | Intent (sạch) | Slot F1 sạch | Utt Acc | " + " | ".join(NOISE) + " | swap-unseen (recall) | swap-unseen (chuẩn hóa độ dài) |",
         "|" + "---|" * (6 + len(NOISE) + 2)]
for label, r in res.items():
    cells = [ms(g(r, s, "slot_f1")) for s in NOISE]
    lines.append(f"| {label} | {r['n_runs']} | {ms(g(r, 'orig', 'intent_acc'))} | {ms(g(r, 'orig', 'slot_f1'))} | "
                 f"{ms(g(r, 'orig', 'utt_acc'))} | " + " | ".join(cells) + f" | {ms(g(r, 'swap_unseen', 'cf_recall'))} | "
                 f"{ms(g(r, 'swap_unseen', 'cf_recall_ln'))} |")
(ROOT / "docs/gd4_test_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
