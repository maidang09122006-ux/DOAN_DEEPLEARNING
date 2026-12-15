"""GĐ4 §2.3: đối thủ "chuẩn hóa trước rồi mới hiểu câu" (restore-then-parse), tự cài, chỉ dùng TRAIN.

Với mỗi token đầu vào, tập ứng viên gồm:
  - chính token đó;
  - nếu token không có dấu: mọi dạng có dấu đã gặp trong train có cùng dạng bỏ dấu (khôi phục dấu);
    token đã có dấu thì giữ nguyên (không "sửa" chữ đã đúng);
  - dạng giải mã Telex theo quy tắc, nếu dạng đó có trong vocab train;
  - dạng đầy đủ của viết tắt (tra ngược bảng ABBREV), nếu có.
Chọn chuỗi ứng viên tốt nhất bằng mô hình ngôn ngữ bigram âm tiết (nội suy với unigram, học trên câu train),
giải mã Viterbi. Độ dài câu giữ nguyên nên nhãn giữ nguyên.

CẢNH BÁO (ghi trong báo cáo): giải mã Telex và tra ngược viết tắt đảo đúng bộ sinh nhiễu của chính mình,
nên kết quả là CẬN TRÊN cho đối thủ này. Chỉ phần khôi phục dấu là phép so công bằng.

Chạy:  python -I -X utf8 scripts/normalize_baseline.py [--split dev|test]
Output: data/processed/vnslu/eval_sets/<split>_norm/*.jsonl (cùng tên tập) + norm_report.json (độ chính xác khôi phục)
"""
import argparse
import json
import math
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import load_dataset, read_jsonl, strip_diacritics_token  # noqa: E402
from slu.noise import ABBREV  # noqa: E402

TONE = {"s": "́", "f": "̀", "r": "̉", "x": "̃", "j": "̣"}
VOWEL = {"aa": "â", "ee": "ê", "oo": "ô", "aw": "ă", "ow": "ơ", "uw": "ư", "dd": "đ"}


def telex_decode(tok):
    """Giải mã chuỗi phím Telex (dấu thanh gõ cuối) -> chữ có dấu. Không chắc thì trả None."""
    low = tok.lower()
    tone = ""
    if len(low) > 1 and low[-1] in TONE and any(c in "aeiouy" for c in low[:-1]):
        tone, low = TONE[low[-1]], low[:-1]
    s = low
    for k, v in VOWEL.items():
        s = s.replace(k, v)
    if tone:
        # đặt dấu thanh vào nguyên âm chính: ưu tiên nguyên âm có mũ/móc, rồi nguyên âm cuối trong cụm (giản lược)
        idx = [i for i, c in enumerate(s) if c in "aăâeêioôơuưy"]
        if not idx:
            return None
        pri = [i for i in idx if s[i] in "ăâêôơư"]
        if pri:
            i = pri[-1]
        elif len(idx) >= 2 and s[idx[-1] + 1:] == "" and s[idx[0]:idx[0] + 2] not in ("qu", "gi"):
            i = idx[-2]                                     # "hoa" -> hòa (cụm nguyên âm mở: dấu ở âm áp chót)
        else:
            i = idx[-1] if len(idx) == 1 else idx[1] if s[idx[0] - 1:idx[0] + 1] in ("qu", "gi") else idx[-1]
        s = s[:i + 1] + tone + s[i + 1:]
    s = unicodedata.normalize("NFC", s)
    return s if s != tok else None


class Normalizer:
    def __init__(self, train_rows, lam=0.7):
        toks = [[t.lower() for t in r["tokens"]] for r in train_rows]
        self.uni = Counter(t for s in toks for t in s)
        self.bi = Counter((a, b) for s in toks for a, b in zip(["<s>"] + s, s + ["</s>"]))
        self.ctx = Counter(a for s in toks for a in ["<s>"] + s)
        self.N = sum(self.uni.values())
        self.V = len(self.uni) + 1
        self.lam = lam
        self.forms = defaultdict(set)
        for t in self.uni:
            self.forms[strip_diacritics_token(t)].add(t)
        self.rev_abbrev = defaultdict(set)
        for full, ab in ABBREV.items():
            self.rev_abbrev[ab].add(full)

    def p(self, a, b):
        pu = (self.uni.get(b, 0) + 0.1) / (self.N + 0.1 * self.V)
        pb = self.bi.get((a, b), 0) / self.ctx[a] if self.ctx.get(a) else 0.0
        return math.log(self.lam * pb + (1 - self.lam) * pu)

    def candidates(self, tok):
        low = tok.lower()
        c = {low} | self.rev_abbrev.get(low, set())
        if strip_diacritics_token(low) == low:              # chỉ khôi phục dấu cho token KHÔNG có dấu
            c |= self.forms.get(low, set())
        d = telex_decode(low)
        if d and d in self.uni:
            c.add(d)
        return sorted(c)

    def restore(self, tokens):
        cands = [self.candidates(t) for t in tokens]
        best = {c: (self.p("<s>", c), [c]) for c in cands[0]} if tokens else {}
        for cs in cands[1:]:
            best = {c: max(((s + self.p(prev, c), path + [c]) for prev, (s, path) in best.items()), key=lambda x: x[0])
                    for c in cs}
        if not best:
            return []
        s, path = max(((s + self.p(c, "</s>"), path) for c, (s, path) in best.items()), key=lambda x: x[0])
        # giữ nguyên hoa/thường của token gốc nếu ứng viên chọn là chính nó
        return [t if c == t.lower() else c for t, c in zip(tokens, path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()
    d = load_dataset("vnslu")
    norm = Normalizer(d["train"])
    clean = {r["id"]: r["tokens"] for r in d[args.split]}
    src = ROOT / "data/processed/vnslu/eval_sets" / args.split
    out = ROOT / "data/processed/vnslu/eval_sets" / f"{args.split}_norm"
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for p in sorted(src.glob("*.jsonl")):
        if p.stem.startswith(("swap", "mask", "select")):
            continue                                       # chỉ áp dụng cho các tập nhiễu (và orig)
        rows = read_jsonl(p)
        new = [{**r, "tokens": norm.restore(r["tokens"])} for r in rows]
        tot = sum(len(r["tokens"]) for r in rows)
        acc_in = sum(a == b for r in rows for a, b in zip(r["tokens"], clean[r["id"]])) / tot
        acc_out = sum(a == b for r in new for a, b in zip(r["tokens"], clean[r["id"]])) / tot
        rep[p.stem] = {"token_acc_before": round(acc_in, 4), "token_acc_after": round(acc_out, 4)}
        with open(out / p.name, "w", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{p.stem:12s} token khớp bản sạch: {100*acc_in:5.1f}% -> {100*acc_out:5.1f}%", flush=True)
    (out / "norm_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
