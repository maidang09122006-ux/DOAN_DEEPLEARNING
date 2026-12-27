"""Trục B (GĐ3): bộ sinh nhiễu văn bản mức âm tiết.

Mọi phép biến đổi là 1 âm tiết -> 1 token, nên chuỗi nhãn BIO giữ nguyên (augmentation hợp lệ).
Mỗi âm tiết được chọn để nhiễu với xác suất `rate`; nếu phép biến đổi không áp dụng được cho âm tiết đó
(ví dụ âm tiết không dấu với telex, hoặc không có trong bảng viết tắt) thì giữ nguyên.
=> Tỉ lệ token THỰC SỰ bị đổi < rate; add_noise trả kèm số này để báo cáo.

Loại nhiễu:
  nodiac : bỏ dấu (NFD, bỏ Mn, đ->d)                     "đèn" -> "den"
  telex  : gõ Telex khi bộ gõ tắt (chưa chuyển)            "đèn" -> "ddenf", "đền" -> "ddeenf", "phòng" -> "phongf"
  abbrev : viết tắt phổ biến (bảng ABBREV, 1 âm tiết -> 1 token) "không" -> "ko"
  mixed  : với mỗi âm tiết được chọn, chọn ngẫu nhiên 1 trong các loại áp dụng được
Bảng viết tắt và tỉ lệ do nhóm tự đặt, không hiệu chỉnh theo dữ liệu thật. Nhiễu theo mẫu người thật nằm ở tập riêng,
sinh từ ViLexNorm (scripts/make_vilex_sets.py), chỉ dùng để đánh giá.
"""
import random
import unicodedata

from slu.data import strip_diacritics_token

# bảng viết tắt nhóm tự lập: chỉ giữ cặp 1 âm tiết -> 1 token để không làm lệch nhãn
ABBREV = {
    "không": "ko", "được": "dc", "với": "vs", "gì": "j", "vậy": "v", "rồi": "r", "mình": "mk",
    "người": "ng", "nhiều": "nhìu", "giờ": "h", "phút": "p", "trước": "trc", "tôi": "t", "bạn": "b",
    "anh": "a", "em": "e", "biết": "bít", "thôi": "thui", "muốn": "mún", "nhé": "nha", "đi": "di",
}

_VOWEL_MARK = {"̂": "{0}{0}",      # dấu mũ: â ê ô -> aa ee oo
               "̆": "{0}w",        # dấu trăng: ă -> aw
               "̛": "{0}w"}        # dấu móc: ơ ư -> ow uw
_TONE = {"́": "s", "̀": "f", "̉": "r", "̃": "x", "̣": "j"}


def to_telex(tok: str) -> str:
    """Âm tiết -> chuỗi phím Telex khi bộ gõ tắt. Dấu thanh gõ ở cuối âm tiết (thói quen phổ biến)."""
    out, tone = [], ""
    for ch in tok:
        if ch in "đĐ":
            out.append("dd" if ch == "đ" else "DD")
            continue
        d = unicodedata.normalize("NFD", ch)
        base, marks = d[0], d[1:]
        s = base
        for m in marks:
            if m in _VOWEL_MARK:
                s = _VOWEL_MARK[m].format(base)
            elif m in _TONE:
                tone = _TONE[m]
        out.append(s)
    return "".join(out) + tone


def _apply(kind, tok):
    if kind == "nodiac":
        return strip_diacritics_token(tok)
    if kind == "telex":
        return to_telex(tok)
    if kind == "abbrev":
        low = tok.lower()
        return ABBREV.get(low, tok)
    raise ValueError(kind)


def _applicable(tok):
    kinds = []
    if strip_diacritics_token(tok) != tok:
        kinds += ["nodiac", "telex"]
    if tok.lower() in ABBREV:
        kinds.append("abbrev")
    return kinds


def noise_tokens(tokens, rate, rng, kinds=("nodiac", "telex", "abbrev")):
    """Nhiễu 'mixed' giới hạn trong `kinds` cho một câu (dùng khi huấn luyện, GĐ4)."""
    out = []
    for t in tokens:
        if rng.random() < rate:
            ks = [k for k in _applicable(t) if k in kinds]
            if ks:
                t = _apply(rng.choice(ks), t)
        out.append(t)
    return out


def add_noise(rows, kind, rate, seed=1234):
    """Trả (rows_mới, thống kê). rows_mới giữ nguyên id/tags/intent, thêm flags 'noise'."""
    rng = random.Random(f"{kind}-{rate}-{seed}")
    out, changed, total = [], 0, 0
    for r in rows:
        toks = []
        for t in r["tokens"]:
            total += 1
            new = t
            if rng.random() < rate:
                if kind == "mixed":
                    ks = _applicable(t)
                    if ks:
                        new = _apply(rng.choice(ks), t)
                else:
                    new = _apply(kind, t)
            changed += new != t
            toks.append(new)
        out.append({**r, "tokens": toks, "flags": list(r.get("flags", [])) + [f"noise:{kind}:{rate}"]})
    return out, {"kind": kind, "rate": rate, "seed": seed, "tokens": total, "changed": changed,
                 "changed_frac": changed / total if total else 0.0}
