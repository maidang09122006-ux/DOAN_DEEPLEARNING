"""GĐ1 – Module 2: EDA cho VN-SLU đã tiền xử lý.

Chạy:  python -I -X utf8 scripts/eda_vnslu.py
Output: docs/eda.md, docs/fig/*.png, data/processed/vnslu/value_groups.json
Nhóm giá trị slot (theo Taillé et al. 2020), so với train, cùng loại slot:
  seen    : chuỗi giá trị đã xuất hiện ở train
  partial : chưa xuất hiện nguyên chuỗi, nhưng có >=1 âm tiết trùng với một giá trị train cùng loại
  new     : không trùng âm tiết nào
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROC, ROOT, read_jsonl, spans_from_bio  # noqa: E402

FIG = ROOT / "docs" / "fig"
FIG.mkdir(parents=True, exist_ok=True)
D = {s: read_jsonl(PROC / f"{s}.jsonl") for s in ["train", "dev", "test"]}


def entities(r):
    return [(t, " ".join(r["tokens"][a:b])) for t, a, b in spans_from_bio(r["tags"])]


train_vals = defaultdict(set)
train_syll = defaultdict(set)
for r in D["train"]:
    for t, v in entities(r):
        train_vals[t].add(v)
        train_syll[t].update(v.split())


def group(t, v):
    if v in train_vals[t]:
        return "seen"
    return "partial" if set(v.split()) & train_syll[t] else "new"


lines = ["# EDA – VN-SLU (GĐ1, sinh tự động bởi `scripts/eda_vnslu.py`)", ""]
add = lines.append

# 1. Kích thước
add("## 1. Kích thước sau tiền xử lý")
add("| Split | Số câu | Số token | Số slot (span) | Câu không có slot |")
add("|---|---|---|---|---|")
for s, rows in D.items():
    nt = sum(len(r["tokens"]) for r in rows)
    ns = sum(len(entities(r)) for r in rows)
    n0 = sum(1 for r in rows if not entities(r))
    add(f"| {s} | {len(rows):,} | {nt:,} | {ns:,} | {n0} ({n0/len(rows):.1%}) |")
add("")

# 2. Intent
add("## 2. Phân bố intent")
it = {s: Counter(r["intent"] for r in rows) for s, rows in D.items()}
add("| Intent | train | dev | test |")
add("|---|---|---|---|")
for k, c in it["train"].most_common():
    add(f"| {k} | {c} | {it['dev'][k]} | {it['test'][k]} |")
add("")
fig, ax = plt.subplots(figsize=(8, 7))
names = [k for k, _ in it["train"].most_common()][::-1]
ax.barh(names, [it["train"][k] for k in names])
ax.set_xlabel("số câu (train)")
ax.set_title("Phân bố intent – train")
fig.tight_layout(); fig.savefig(FIG / "intent_train.png", dpi=120); plt.close(fig)
add("![intent](fig/intent_train.png)")
add("")

# 3. Slot + intent nào dùng slot nào
add("## 3. Slot type: tần suất và intent sử dụng")
st = Counter(t for r in D["train"] for t, _ in entities(r))
slot_int = defaultdict(Counter)
for r in D["train"]:
    for t, _ in entities(r):
        slot_int[t][r["intent"]] += 1
add("| Slot | #train | #giá trị khác nhau | Intent dùng nhiều nhất (tối đa 3) |")
add("|---|---|---|---|")
for t, c in st.most_common():
    top = ", ".join(f"{i} ({n})" for i, n in slot_int[t].most_common(3))
    add(f"| `{t}` | {c} | {len(train_vals[t])} | {top} |")
add("")

# 4. Độ dài
add("## 4. Độ dài câu (âm tiết) và số slot/câu")
add("| Split | min | median | p95 | max | slot/câu (TB) |")
add("|---|---|---|---|---|---|")
for s, rows in D.items():
    L = sorted(len(r["tokens"]) for r in rows)
    k = sum(len(entities(r)) for r in rows) / len(rows)
    add(f"| {s} | {L[0]} | {L[len(L)//2]} | {L[int(.95*len(L))]} | {L[-1]} | {k:.2f} |")
fig, ax = plt.subplots(figsize=(7, 3.5))
for s in ["train", "dev", "test"]:
    ax.hist([len(r["tokens"]) for r in D[s]], bins=40, alpha=.5, density=True, label=s)
ax.set_xlabel("số âm tiết"); ax.legend(); fig.tight_layout()
fig.savefig(FIG / "length.png", dpi=120); plt.close(fig)
add("")
add("![length](fig/length.png)")
add("")

# 5. Value shift: seen/partial/new
add("## 5. Value shift: nhóm giá trị slot so với train (Taillé et al. 2020)")
add("Tính trên **mỗi lần xuất hiện** của slot (occurrence), không phải giá trị khác nhau.")
add("")
groups = {}
add("| Split | seen | partial | new | Câu có ≥1 slot partial/new |")
add("|---|---|---|---|---|")
for s in ["dev", "test"]:
    g = Counter()
    utt = 0
    per = []
    for r in D[s]:
        gs = [group(t, v) for t, v in entities(r)]
        g.update(gs)
        utt += any(x != "seen" for x in gs)
        per.append({"id": r["id"], "groups": gs})
    n = sum(g.values())
    add(f"| {s} | {g['seen']} ({g['seen']/n:.1%}) | {g['partial']} ({g['partial']/n:.1%}) | "
        f"{g['new']} ({g['new']/n:.1%}) | {utt} ({utt/len(D[s]):.1%}) |")
    groups[s] = per
add("")
add("### Theo loại slot (dev), sắp theo tỉ lệ không-seen giảm dần")
add("| Slot | #dev | seen | partial | new | Entity coverage (Fu 2020)* |")
add("|---|---|---|---|---|---|")
by = defaultdict(Counter)
for r in D["dev"]:
    for t, v in entities(r):
        by[t][group(t, v)] += 1
rows = sorted(by.items(), key=lambda kv: -(1 - kv[1]["seen"] / sum(kv[1].values())))
for t, c in rows:
    n = sum(c.values())
    add(f"| `{t}` | {n} | {c['seen']/n:.0%} | {c['partial']/n:.0%} | {c['new']/n:.0%} | {c['seen']/n:.2f} |")
add("")
add("\\* Ở đây entity coverage được đơn giản hóa thành tỉ lệ occurrence ở dev có giá trị đã gặp ở train, cùng loại slot.")
add("")
# Ví dụ
add("### Ví dụ giá trị `new` ở dev")
ex = Counter()
for r in D["dev"]:
    for t, v in entities(r):
        if group(t, v) == "new":
            ex[(t, v)] += 1
for (t, v), _ in list(ex.items())[:12]:
    add(f"- `{t}`: «{v}»")
add("")

(PROC / "value_groups.json").write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
(ROOT / "docs" / "eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
