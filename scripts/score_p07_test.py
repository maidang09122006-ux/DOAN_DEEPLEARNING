"""P0-7: chấm TEST đúng MỘT LẦN cho recipe F = R4 (preregistration mục 2). Đọc dự đoán đã lưu, không chạy lại mô hình.

So với mốc R0 (B2 + A + B, đã chấm test ở GĐ4) bằng đúng cùng hàm chấm và cùng tập.
Tập: orig; nhiễu (mixed_0.3, nodiac_1.0, telex_0.3, abbrev_0.3, vilex_1x, vilex_3x); swap_seen, swap_unseen.
Báo thêm (không dùng để chọn): bootstrap ghép câu R4 − R0 trên orig, mixed_0.3, vilex_1x; số nhãn I- sai luật trên orig.
Output: docs/p07_test.json, docs/p07_test_table.md.   Chạy: python -I -X utf8 scripts/score_p07_test.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from slu.data import load_dataset, read_jsonl  # noqa: E402
from slu.metrics import build_value_index, evaluate, strict_spans, vnslu_domain  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "test"]   # bootstrap_gd4 đọc sys.argv lúc import ("test" -> split test)
import bootstrap_gd4 as bs  # noqa: E402
sys.argv = _argv

SETS_DIR = ROOT / "data/processed/vnslu/eval_sets/test"
NOISE = ["mixed_0.3", "nodiac_1.0", "telex_0.3", "abbrev_0.3", "vilex_1x", "vilex_3x"]
SUB = "suite_preds_test"
CONFIGS = [("R0 (B2 + A + B)", "g4_b2_sub0.5_noise0.5"), ("R4 (B2 + A + B, LR CRF 1e-3)", "p04_r4")]
BOOT_SETS = ["orig", "mixed_0.3", "vilex_1x"]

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


def invalid_I(tags_list):
    bad = tot = 0
    for tags in tags_list:
        prev = "O"
        for t in tags:
            if t.startswith("I-"):
                tot += 1
                bad += prev[2:] != t[2:] or prev == "O"
            prev = t
    return bad, tot


def runs_of(prefix):
    ps = glob.glob(str(ROOT / "experiments/runs/*/")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/"))
    return sorted(p for p in ps if re.sub(r"_s\d+.*$", "", Path(p.rstrip("/\\")).name) == prefix and (Path(p) / SUB).exists())


res = {}
for label, prefix in CONFIGS:
    dirs = runs_of(prefix)
    assert len(dirs) == 3, f"{label}: cần 3 run có {SUB}, thấy {len(dirs)}"
    per, inv = [], [0, 0]
    for rd in dirs:
        out = {}
        for name in ["orig"] + NOISE + ["swap_seen", "swap_unseen"]:
            rows = sets[name]
            P = {x["id"]: x for x in read_jsonl(Path(rd) / SUB / f"{name}.jsonl")}
            if name.startswith("swap"):
                raw, ln = cf_recalls(rows, P)
                out[name] = {"cf_recall": raw, "cf_recall_ln": ln}
                continue
            kw = dict(value_index=vidx, domain_fn=vnslu_domain)
            if name != "orig":
                kw["group_tokens"] = [clean_tok[r["id"]] for r in rows]
            out[name] = evaluate(rows, [P[r["id"]]["pred_tags"] for r in rows], [P[r["id"]]["pred_intent"] for r in rows], **kw)
            if name == "orig":
                b, t = invalid_I([P[r["id"]]["pred_tags"] for r in rows])
                inv[0] += b
                inv[1] += t
        per.append(out)
    res[label] = {"prefix": prefix, "runs": [Path(x.rstrip("/\\")).name for x in dirs], "per_seed": per,
                  "invalid_I_orig": inv}

boot = {s: bs.compare(("p04_r4", s, "raw"), ("g4_b2_sub0.5_noise0.5", s, "raw"), "slot_f1") for s in BOOT_SETS}
(ROOT / "docs/p07_test.json").write_text(json.dumps({"scores": res, "bootstrap_R4_minus_R0": boot},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")


def ms(vals):
    v = np.array(vals, float) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}".replace(".", ",")


g = lambda r, s, k: [x[s][k] for x in r["per_seed"]]  # noqa: E731
lines = ["# P0-7: chấm test R4 (một lần, theo preregistration mục 2)", "",
         "Slot F1 trên TEST (trung bình ± độ lệch chuẩn qua 3 seed), trừ cột Intent và Utt.", "",
         "| Recipe | Intent (sạch) | Slot F1 sạch | Utt Acc | " + " | ".join(NOISE) +
         " | swap-unseen (recall) | swap-unseen (chuẩn hóa độ dài) | I- sai luật (orig, 3 seed) |",
         "|" + "---|" * (4 + len(NOISE) + 3)]
for label, r in res.items():
    lines.append(f"| {label} | {ms(g(r, 'orig', 'intent_acc'))} | {ms(g(r, 'orig', 'slot_f1'))} | {ms(g(r, 'orig', 'utt_acc'))} | "
                 + " | ".join(ms(g(r, s, "slot_f1")) for s in NOISE)
                 + f" | {ms(g(r, 'swap_unseen', 'cf_recall'))} | {ms(g(r, 'swap_unseen', 'cf_recall_ln'))} | "
                 f"{r['invalid_I_orig'][0]} / {r['invalid_I_orig'][1]} |")
lines += ["", "Bootstrap ghép câu, Slot F1, R4 − R0 (B = 10.000, seed 2024). Chỉ báo cáo, không dùng để chọn.", "",
          "| Tập | Δ (điểm) | KTC 95% |", "|---|---|---|"]
for s, b in boot.items():
    lines.append(f"| {s} | {b['diff']*100:+.2f} | [{b['ci95'][0]*100:.2f}; {b['ci95'][1]*100:.2f}] |".replace(".", ","))
(ROOT / "docs/p07_test_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
