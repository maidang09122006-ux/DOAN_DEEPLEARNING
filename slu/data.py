"""Đọc dữ liệu đã tiền xử lý + bảng nhãn + biến thể nhiễu."""
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dataset(name, data_root=None):
    d = Path(data_root or ROOT / "data" / "processed") / name
    return {s: read_jsonl(d / f"{s}.jsonl") for s in ["train", "dev", "test"]}


def strip_diacritics_token(tok: str) -> str:
    s = unicodedata.normalize("NFD", tok)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def no_diacritics(rows):
    """Trục B: bỏ dấu toàn bộ câu (nhãn giữ nguyên)."""
    return [{**r, "tokens": [strip_diacritics_token(t) for t in r["tokens"]]} for r in rows]


class Labels:
    """Bảng nhãn lấy từ train. Nhãn lạ ở dev/test -> UNK khi huấn luyện; lúc chấm so chuỗi gốc."""

    def __init__(self, train_rows):
        self.intents = ["UNK"] + sorted(Counter(r["intent"] for r in train_rows))
        slots = sorted({t[2:] for r in train_rows for t in r["tags"] if t != "O"})
        self.tags = ["O"] + [p + s for s in slots for p in ("B-", "I-")]
        self.i2id = {x: i for i, x in enumerate(self.intents)}
        self.t2id = {x: i for i, x in enumerate(self.tags)}

    def intent_id(self, x):
        return self.i2id.get(x, 0)

    def tag_id(self, x):
        return self.t2id.get(x, 0)

    def to_dict(self):
        return {"intents": self.intents, "tags": self.tags}


class Vocab:
    """Vocab âm tiết cho BiLSTM (PAD=0, UNK=1) + vocab ký tự."""

    def __init__(self, train_rows, min_freq=1):
        c = Counter(t for r in train_rows for t in r["tokens"])
        self.itos = ["<pad>", "<unk>"] + sorted(t for t, n in c.items() if n >= min_freq)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        cc = Counter(ch for r in train_rows for t in r["tokens"] for ch in t)
        self.chars = ["<pad>", "<unk>"] + sorted(cc)
        self.ctoi = {ch: i for i, ch in enumerate(self.chars)}

    def ids(self, tokens):
        return [self.stoi.get(t, 1) for t in tokens]

    def char_ids(self, tok, maxlen=20):
        return [self.ctoi.get(ch, 1) for ch in tok[:maxlen]]
