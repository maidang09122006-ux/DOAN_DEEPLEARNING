"""GĐ1 – đo thời gian huấn luyện XLM-R-base trên CPU để quyết định có cần Kaggle không.

Chạy:  python -I -X utf8 scripts/time_xlmr.py [model_name] [n_sent]
Đo forward+backward+optimizer step trên n_sent câu train (batch 32), rồi ngoại suy cho 1 epoch.
"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROC, read_jsonl  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "FacebookAI/xlm-roberta-base"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 640
torch.manual_seed(42)
train = read_jsonl(PROC / "train.jsonl")
rows = train[:n]
slots = (PROC / "slots.txt").read_text(encoding="utf-8").split()
labels = ["O"] + [p + s for s in slots for p in ("B-", "I-")]

t0 = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForTokenClassification.from_pretrained(name, num_labels=len(labels))
print(f"load {time.time()-t0:.1f}s, params={sum(p.numel() for p in model.parameters())/1e6:.0f}M, threads={torch.get_num_threads()}")

enc_len = [len(tok(r["tokens"], is_split_into_words=True)["input_ids"]) for r in train[:3000]]
enc_len.sort()
print(f"subword len: median={enc_len[len(enc_len)//2]} p95={enc_len[int(.95*len(enc_len))]} max={enc_len[-1]}")

opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
model.train()
B = 32
t0 = time.time()
for i in range(0, n, B):
    batch = rows[i:i + B]
    enc = tok([r["tokens"] for r in batch], is_split_into_words=True, padding=True, truncation=True,
              max_length=64, return_tensors="pt")
    y = torch.zeros_like(enc["input_ids"])  # nhãn giả, chỉ để đo thời gian
    out = model(**enc, labels=y)
    out.loss.backward()
    opt.step(); opt.zero_grad()
dt = time.time() - t0
per_epoch = dt / n * len(train)
print(f"{n} câu: {dt:.1f}s -> ước lượng 1 epoch ({len(train)} câu) = {per_epoch/60:.1f} phút")
