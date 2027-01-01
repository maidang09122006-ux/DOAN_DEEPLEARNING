"""GĐ4: augmentation khi huấn luyện, áp dụng lại MỖI EPOCH (seed theo epoch).

Thứ tự: substitute (mạch A) -> value_mask (mạch A) -> noisy (mạch B). Mọi phép giữ nhãn hợp lệ:
  noisy      : 1 âm tiết -> 1 token, nhãn giữ nguyên.
  substitute : thay giá trị span bằng giá trị khác cùng (loại, intent) lấy từ TRAIN, nhãn dựng lại.
               Ràng buộc intent vì intent phụ thuộc giá trị (đèn -> "độ sáng"), xem docs/gd3_results.md §2.
  value_mask : thay span bằng MỘT token mask (nhãn B-loại), đúng như phép thử mask của GĐ3.
Config (khối `augment:` trong yaml):
  noise:      {q: 0.5, rates: [0.1, 0.3, 0.5], kinds: [nodiac, telex, abbrev]}   q = xác suất giữ câu sạch
  substitute: {p: 0.2}
  value_mask: {p: 0.1}
"""
import random

from slu.counterfactual import MASK, _rebuild
from slu.metrics import strict_spans
from slu.noise import noise_tokens


def build_sub_pool(train_rows):
    pool = {}
    for r in train_rows:
        for t, a, b in strict_spans(r["tags"]):
            pool.setdefault((t, r["intent"]), set()).add(tuple(r["tokens"][a:b]))
    return {k: sorted(v) for k, v in pool.items() if len(v) >= 2}


def substitute(r, pool, p, rng):
    repl = {}
    for t, a, b in strict_spans(r["tags"]):
        cand = pool.get((t, r["intent"]))
        if cand and rng.random() < p:
            orig = tuple(r["tokens"][a:b])
            v = cand[rng.randrange(len(cand))]
            if v != orig:
                repl[(t, a, b)] = v
    if not repl:
        return r
    toks, tags, _ = _rebuild(r, repl)
    return {**r, "tokens": toks, "tags": tags}


def value_mask(r, p, rng, mask_token=MASK):
    repl = {s: [mask_token] for s in strict_spans(r["tags"]) if rng.random() < p}
    if not repl:
        return r
    toks, tags, _ = _rebuild(r, repl)
    return {**r, "tokens": toks, "tags": tags}


def noisy(r, cfg, rng):
    if rng.random() < cfg.get("q", 0.5):
        return r
    rate = rng.choice(cfg.get("rates", [0.1, 0.3, 0.5]))
    return {**r, "tokens": noise_tokens(r["tokens"], rate, rng, tuple(cfg.get("kinds", ["nodiac", "telex", "abbrev"])))}


class Augmenter:
    def __init__(self, cfg, train_rows, seed):
        self.cfg, self.train, self.seed = cfg or {}, train_rows, seed
        self.pool = build_sub_pool(train_rows) if "substitute" in self.cfg else None

    def __bool__(self):
        return bool(self.cfg)

    def epoch(self, ep):
        rng = random.Random(f"aug-{self.seed}-{ep}")
        out = []
        for r in self.train:
            if "substitute" in self.cfg:
                r = substitute(r, self.pool, self.cfg["substitute"]["p"], rng)
            if "value_mask" in self.cfg:
                r = value_mask(r, self.cfg["value_mask"]["p"], rng)
            if "noise" in self.cfg:
                r = noisy(r, self.cfg["noise"], rng)
            out.append(r)
        return out
