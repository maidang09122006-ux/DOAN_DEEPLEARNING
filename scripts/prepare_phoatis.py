"""Chuyển PhoATIS (syllable-level, định dạng JointBERT) sang jsonl chung {id, tokens, tags, intent}.

Chạy:  python -I -X utf8 scripts/prepare_phoatis.py
Nguồn: https://github.com/VinAIResearch/JointIDSF/tree/main/PhoATIS/syllable-level
Điều khoản: chỉ dùng cho research/education, KHÔNG phân phối lại (data/ đã nằm trong .gitignore).
"""
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw" / "phoatis", ROOT / "data" / "processed" / "phoatis"
OUT.mkdir(parents=True, exist_ok=True)
report = {}
for s in ["train", "dev", "test"]:
    rd = lambda f: (RAW / s / f).read_text(encoding="utf-8").rstrip("\n").split("\n")  # noqa: E731
    seq_in, seq_out, lab = rd("seq.in"), rd("seq.out"), rd("label")
    assert len(seq_in) == len(seq_out) == len(lab), s
    bad = 0
    with open(OUT / f"{s}.jsonl", "w", encoding="utf-8") as f:
        for k, (x, y, l) in enumerate(zip(seq_in, seq_out, lab)):
            toks = unicodedata.normalize("NFC", x).split()
            tags = y.split()
            if len(toks) != len(tags):
                bad += 1
                continue
            f.write(json.dumps({"id": f"{s}-{k}", "tokens": toks, "tags": tags, "intent": l.strip()}, ensure_ascii=False) + "\n")
    report[s] = {"n": len(seq_in), "len_mismatch_dropped": bad}
print(json.dumps(report, indent=1))
sys.exit(0)
