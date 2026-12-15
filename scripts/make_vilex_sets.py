"""GĐ4 (bổ sung): tập nhiễu theo MẪU NGƯỜI THẬT, rút từ ViLexNorm (Nguyen et al., EACL 2024; CC BY-NC-SA 4.0).

Vì sao: nhiễu GĐ3 (nodiac/telex/abbrev) do chính mình đặt quy tắc, nên restore-then-parse đảo ngược được gần hết.
ViLexNorm là các cặp (bình luận gốc, bản chuẩn hóa) do người thật viết và người gán nhãn chuẩn hóa. Ta rút ánh xạ
từ chuẩn -> dạng nhiễu kèm TẦN SUẤT THẬT, rồi áp lên câu VN-SLU. Không ai trong pipeline (bộ sinh nhiễu huấn luyện,
bảng ABBREV, normalizer) được thiết kế theo ánh xạ này.

Cách làm:
  - Chỉ lấy cặp câu cùng số token; so từng vị trí; giữ cặp từ đơn (chữ/số, không dấu câu), viết thường.
  - Ánh xạ cho bộ đánh giá rút từ ViLexNorm DEV+TEST; ViLexNorm TRAIN để dành (nếu sau này dùng để huấn luyện,
    hai phía không chồng nhau).
  - Lọc: từ chuẩn xuất hiện >= 5 lần; dạng nhiễu xuất hiện >= 2 lần (bỏ lỗi gõ ngẫu nhiên một lần như "ngườiiii").
  - Mỗi token w của câu VN-SLU: với xác suất min(1, k * p_w) (p_w = tỉ lệ w bị viết nhiễu trong ViLexNorm),
    thay bằng một dạng nhiễu lấy mẫu theo tần suất. k=1: mức tự nhiên; k=3: nặng hơn.
  - 1 token -> 1 token nên nhãn giữ nguyên.

Chạy:  python -I -X utf8 scripts/make_vilex_sets.py
Output: data/processed/vnslu/eval_sets/{dev,test}/vilex_{1x,3x}.jsonl + data/processed/vnslu/vilex_map.json
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import load_dataset  # noqa: E402

SRC = ROOT / "data" / "external" / "vilexnorm"
WORD = re.compile(r"^[\wÀ-ỹđĐ]+$")
MIN_W, MIN_FORM, SEED = 5, 2, 1234


def build_map(splits):
    tot, noisy = Counter(), defaultdict(Counter)
    for s in splits:
        with open(SRC / f"{s}.csv", encoding="utf-8") as f:
            for x in csv.DictReader(f):
                o, n = x["original"].lower().split(), x["normalized"].lower().split()
                if len(o) != len(n):
                    continue
                for a, b in zip(o, n):
                    if WORD.match(a) and WORD.match(b):
                        tot[b] += 1
                        if a != b:
                            noisy[b][a] += 1
    m = {}
    for w, c in noisy.items():
        forms = {a: k for a, k in c.items() if k >= MIN_FORM}
        if tot[w] >= MIN_W and forms:
            m[w] = {"p": sum(forms.values()) / tot[w], "forms": forms, "n": tot[w]}
    return m


def apply(rows, m, k, seed):
    rng = random.Random(f"vilex-{k}-{seed}")
    out, changed, total = [], 0, 0
    for r in rows:
        toks = []
        for t in r["tokens"]:
            e = m.get(t.lower())
            total += 1
            if e and rng.random() < min(1.0, k * e["p"]):
                forms, wts = zip(*sorted(e["forms"].items()))
                toks.append(rng.choices(forms, wts)[0])
                changed += 1
            else:
                toks.append(t)
        out.append({**r, "tokens": toks})
    return out, changed / total


def main():
    m = build_map(["dev", "test"])
    (ROOT / "data/processed/vnslu/vilex_map.json").write_text(json.dumps(m, ensure_ascii=False, indent=0), encoding="utf-8")
    print("số từ chuẩn có dạng nhiễu:", len(m))
    d = load_dataset("vnslu")
    for split in ["dev", "test"]:
        out = ROOT / "data/processed/vnslu/eval_sets" / split
        rep_p = out / "sets_report.json"
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        for k in [1, 3]:
            rows, frac = apply(d[split], m, k, SEED)
            with open(out / f"vilex_{k}x.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            rep["sets"][f"vilex_{k}x"] = {"n": len(rows), "changed_frac": round(frac, 4), "source": "ViLexNorm dev+test"}
            print(split, f"vilex_{k}x", len(rows), f"token bị đổi {100*frac:.1f}%")
        rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
