"""GĐ1 – Module 1: chuyển VN-SLU (span trong ngoặc) sang BIO mức âm tiết.

Chạy:  python -I -X utf8 scripts/prepare_vnslu.py
Input : data/raw/vnslu/{train,dev,test}.jsonl, configs/slot_map.yaml
Output: data/processed/vnslu/{split}.jsonl  {id, tokens, tags, intent, flags}
        data/processed/vnslu/{intents,slots}.txt (nhãn lấy từ train)
        data/processed/vnslu/prep_report.json
Quy tắc đã duyệt (docs/gd1_spec.md): E1 bỏ câu lỗi ở train/dev, giữ + gắn cờ ở test; E2–E5 qua slot_map.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROC, ROOT, nfc, read_jsonl, tokenize, write_jsonl  # noqa: E402

SPAN = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]+?)\s*\]")
slot_map = {nfc(k): v for k, v in yaml.safe_load(open(ROOT / "configs" / "slot_map.yaml", encoding="utf-8")).items()}


def convert(r):
    ann = nfc(r["sentence_annotation"])
    tokens, tags, ents, pos = [], [], [], 0
    for m in SPAN.finditer(ann):
        for t in tokenize(ann[pos:m.start()]):
            tokens.append(t); tags.append("O")
        typ = slot_map.get(m.group(1).strip(), m.group(1).strip())
        val = tokenize(m.group(2))
        for i, t in enumerate(val):
            tokens.append(t); tags.append(("B-" if i == 0 else "I-") + typ)
        ents.append((typ, " ".join(val)))
        pos = m.end()
    for t in tokenize(ann[pos:]):
        tokens.append(t); tags.append("O")

    flags = []
    if tokens != tokenize(r["sentence"]):
        flags.append("broken_annotation")          # E1: span cắt ngang chữ / lệch câu gốc
    gold = [(slot_map.get(nfc(e["type"]).strip(), nfc(e["type"]).strip()), " ".join(tokenize(e["filler"]))) for e in r["entities"]]
    if gold != ents:
        flags.append("entities_mismatch")
    if any(not v for _, v in ents):
        flags.append("empty_span")
    return {"id": r["id"], "tokens": tokens, "tags": tags, "intent": nfc(r["intent"]).strip(), "flags": flags}


def main():
    report = {"slot_map": slot_map}
    out = {}
    for split in ["train", "dev", "test"]:
        rows = [convert(r) for r in read_jsonl(ROOT / "data" / "raw" / "vnslu" / f"{split}.jsonl")]
        flag_count = Counter(f for r in rows for f in r["flags"])
        if split == "test":
            kept = rows                                # E1: giữ nguyên test, chỉ gắn cờ
        else:
            kept = [r for r in rows if "broken_annotation" not in r["flags"]]
        examples = [" ".join(r["tokens"]) for r in rows if r["flags"]][:5]
        report[split] = {"raw": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept),
                         "flags": dict(flag_count), "flag_examples": examples}
        write_jsonl(PROC / f"{split}.jsonl", kept)
        out[split] = kept

    intents = sorted(Counter(r["intent"] for r in out["train"]))
    slots = sorted({t[2:] for r in out["train"] for t in r["tags"] if t != "O"})
    (PROC / "intents.txt").write_text("\n".join(intents) + "\n", encoding="utf-8")
    (PROC / "slots.txt").write_text("\n".join(slots) + "\n", encoding="utf-8")
    for split in ["dev", "test"]:
        report[split]["intent_not_in_train"] = sorted({r["intent"] for r in out[split]} - set(intents))
        report[split]["slot_not_in_train"] = sorted({t[2:] for r in out[split] for t in r["tags"] if t != "O"} - set(slots))
    report["n_intents"], report["n_slots"] = len(intents), len(slots)
    report["slots"] = slots
    (PROC / "prep_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "slots"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
