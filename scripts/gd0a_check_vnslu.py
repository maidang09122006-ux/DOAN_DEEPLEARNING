"""GĐ0a – Kiểm tra nhanh bản phát hành VN-SLU (chỉ file nhãn, không audio).

Chạy:  python -I -X utf8 DOAN/scripts/gd0a_check_vnslu.py DOAN/data/raw/vnslu
In ra: số câu mỗi split, các trường, số intent/slot, chồng lấn giữa các split,
       kiểm tra tính nhất quán của nhãn, SHA-256 của từng file.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
splits = {}
for name in ["train", "dev", "test"]:
    p = root / f"{name}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    splits[name] = rows
    print(f"{name:5s} n={len(rows):6d}  sha256={hashlib.sha256(p.read_bytes()).hexdigest()}")
print("total", sum(len(v) for v in splits.values()))

# 1. Trường dữ liệu
keys = Counter(k for rows in splits.values() for r in rows for k in r)
print("\n[fields]", dict(keys))

# 2. Nhãn
for name, rows in splits.items():
    it = Counter(r["intent"] for r in rows)
    st = Counter(e["type"] for r in rows for e in r["entities"])
    print(f"[{name}] #intent={len(it)} #slot_type={len(st)} "
          f"min/max intent count={min(it.values())}/{max(it.values())}")
all_int = set(r["intent"] for rows in splits.values() for r in rows)
all_slot = Counter(e["type"] for rows in splits.values() for r in rows for e in r["entities"])
print("intent ngoài train:", {s: sorted(set(r["intent"] for r in splits[s]) - set(r["intent"] for r in splits["train"])) for s in ["dev", "test"]})
print("slot types:", dict(all_slot.most_common()))

# 3. Chồng lấn giữa split (leakage)
def ids(s): return set(r["id"] for r in splits[s])
def sents(s): return set(r["sentence"].strip().lower() for r in splits[s])
def files(s): return set(r.get("file") for r in splits[s])
for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
    print(f"[overlap {a}-{b}] id={len(ids(a) & ids(b))} file={len(files(a) & files(b))} "
          f"sentence={len(sents(a) & sents(b))}")

# 4. Giá trị slot chưa gặp (value shift)
def vals(s): return set((e["type"], e["filler"].strip().lower()) for r in splits[s] for e in r["entities"])
tr = vals("train")
for s in ["dev", "test"]:
    v = vals(s)
    ents = [(e["type"], e["filler"].strip().lower()) for r in splits[s] for e in r["entities"]]
    unseen_occ = sum(1 for x in ents if x not in tr)
    utt_unseen = sum(1 for r in splits[s] if any((e["type"], e["filler"].strip().lower()) not in tr for e in r["entities"]))
    print(f"[value shift {s}] distinct values={len(v)} unseen-in-train={len(v - tr)} "
          f"({len(v - tr)/max(len(v),1):.1%}); entity occurrences unseen={unseen_occ}/{len(ents)} "
          f"({unseen_occ/max(len(ents),1):.1%}); utterances having >=1 unseen value={utt_unseen}/{len(splits[s])} "
          f"({utt_unseen/len(splits[s]):.1%})")
by_type = Counter()
by_type_unseen = Counter()
for t, f in vals("test"):
    by_type[t] += 1
    by_type_unseen[t] += (t, f) not in tr
print("unseen test values by type:", {t: f"{by_type_unseen[t]}/{by_type[t]}" for t in by_type})

# 5. Nhất quán nhãn: bỏ ngoặc trong sentence_annotation có ra sentence không?
pat = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]+?)\s*\]")
bad_strip, bad_ent, empty = 0, 0, 0
examples = []
for name, rows in splits.items():
    for r in rows:
        ann = r["sentence_annotation"]
        stripped = re.sub(r"\s+", " ", pat.sub(lambda m: m.group(2), ann)).strip()
        if stripped != re.sub(r"\s+", " ", r["sentence"]).strip():
            bad_strip += 1
            if len(examples) < 3: examples.append((name, r["sentence"], ann))
        parsed = [(m.group(1).strip(), m.group(2).strip()) for m in pat.finditer(ann)]
        if parsed != [(e["type"].strip(), e["filler"].strip()) for e in r["entities"]]:
            bad_ent += 1
        if not r["sentence"].strip():
            empty += 1
print(f"\n[consistency] annotation!=sentence: {bad_strip}; entities!=annotation: {bad_ent}; empty: {empty}")
for e in examples:
    print("  ex:", e)

# 6. Độ dài câu (âm tiết)
for name, rows in splits.items():
    L = sorted(len(r["sentence"].split()) for r in rows)
    print(f"[len {name}] min={L[0]} median={L[len(L)//2]} p95={L[int(.95*len(L))]} max={L[-1]}")
