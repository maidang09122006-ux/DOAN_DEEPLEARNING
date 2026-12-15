"""GĐ3: sinh MỘT LẦN các tập đánh giá trên dev, lưu file để mọi mô hình chấm trên đúng cùng câu.

Chạy:  python -I -X utf8 scripts/make_eval_sets.py [--split dev|test]
  --split test (GĐ4): sinh CÙNG quy trình cho test; kho giá trị swap vẫn lấy từ DEV (không đụng văn bản test).
  Tập test chỉ dùng để lưu dự đoán, chấm một lần ở cuối GĐ4.
  Dev có thêm select_mixed_0.3 (seed 777): CHỈ dùng để chọn siêu tham số GĐ4, không báo cáo.
Output: data/processed/vnslu/eval_sets/dev/<tên>.jsonl + sets_report.json
  orig, nodiac_1.0, {nodiac,telex,abbrev,mixed}_{0.1,0.3,0.5}   (trục B)
  swap_seen, swap_unseen, mask                                  (trục A, RQ2)
Kho giá trị unseen cho swap lấy từ dev (spec GĐ3 Q2, đã duyệt); không đụng văn bản test.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.counterfactual import build_pools, mask, swap  # noqa: E402
from slu.data import load_dataset  # noqa: E402
from slu.metrics import build_value_index, value_group  # noqa: E402
from slu.noise import add_noise  # noqa: E402

import argparse  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev", choices=["dev", "test"])
SPLIT = ap.parse_args().split
SEED = 1234
OUT = ROOT / "data" / "processed" / "vnslu" / "eval_sets" / SPLIT
OUT.mkdir(parents=True, exist_ok=True)

d = load_dataset("vnslu")
train, dev = d["train"], d["dev"]
target = d[SPLIT]
idx = build_value_index(train)
rep = {"seed": SEED, "sets": {}}


def save(name, rows, **info):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep["sets"][name] = {"n": len(rows), **info}
    print(name, len(rows), info)


save("orig", target)
for kind, rates in [("nodiac", [0.1, 0.3, 0.5, 1.0]), ("telex", [0.1, 0.3, 0.5]),
                    ("abbrev", [0.1, 0.3, 0.5]), ("mixed", [0.1, 0.3, 0.5])]:
    for rate in rates:
        rows, st = add_noise(target, kind, rate, SEED)
        save(f"{kind}_{rate}", rows, changed_frac=round(st["changed_frac"], 4))
if SPLIT == "dev":
    rows, st = add_noise(dev, "mixed", 0.3, 777)
    save("select_mixed_0.3", rows, changed_frac=round(st["changed_frac"], 4), note="chỉ để chọn siêu tham số GĐ4")

pools = build_pools(train, dev, idx, min_pool=5)
rep["swap_types"] = {t: len(v) for t, v in pools[1].items()}
for mode in ["seen", "unseen"]:
    rows = swap(target, pools, mode, SEED)
    grp = Counter(value_group(idx, t, r["tokens"][a:b]) for r in rows for t, a, b in r["cf_spans"])
    save(f"swap_{mode}", rows, n_spans=sum(len(r["cf_spans"]) for r in rows), groups=dict(grp))
rows = mask(target)
save("mask", rows, n_spans=sum(len(r["cf_spans"]) for r in rows))

(OUT / "sets_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
