"""Hàm dùng chung cho mọi script của đồ án."""
import csv
import json
import re
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "vnslu"

# Token mức âm tiết: số thập phân / phần trăm giữ nguyên; tách dấu câu thành token riêng.
_TOK = re.compile(r"\d+(?:[.,]\d+)+%?|[^\s,.?!;:()\"]+|[,.?!;:()\"]")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def tokenize(text: str) -> list[str]:
    return _TOK.findall(nfc(text))


def strip_diacritics(tok: str) -> str:
    """Bỏ dấu tiếng Việt: 'đèn' -> 'den'. Dùng cho trục B (nhiễu mất dấu)."""
    s = unicodedata.normalize("NFD", tok)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def spans_from_bio(tags):
    """BIO -> list (type, start, end_exclusive). I- lạc (không có B- trước) được coi như B-."""
    spans, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur is not None:
                spans.append((cur[0], cur[1], i))
                cur = None
            if t != "O":
                cur = (t[2:], i)
    return spans


def log_run(phase, model, data, split, seed, metrics: dict, config: dict | None = None):
    """Ghi 1 dòng vào experiments/log.csv."""
    p = ROOT / "experiments" / "log.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "phase", "model", "data", "split", "seed", "metrics", "config"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), phase, model, data, split, seed,
                    json.dumps(metrics, ensure_ascii=False), json.dumps(config or {}, ensure_ascii=False)])
