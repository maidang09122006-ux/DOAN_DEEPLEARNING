"""Trục A (GĐ3, RQ2): tập đánh giá phản thực tế — value swap và value mask.

value swap: thay giá trị của slot bằng giá trị khác CÙNG LOẠI, giữ nguyên ngữ cảnh.
  mode="seen"   : giá trị lấy từ train (mô hình đã gặp)     -> đối chứng "chỉ đổi giá trị"
  mode="unseen" : giá trị unseen (new + partial) lấy từ kho dev -> tác động của giá trị lạ
  Cả hai mode thay ĐÚNG cùng các span (cùng thứ tự duyệt), chỉ khác kho giá trị.
  Chỉ thay loại slot có kho unseen >= min_pool giá trị khác nhau; span loại khác giữ nguyên.
  Câu không có span nào được thay bị loại khỏi tập (để orig/swap so trên cùng tập câu).
value mask: thay mỗi span bằng MỘT token mask (nhãn B-loại) -> mô hình chỉ còn ngữ cảnh.

Mỗi câu đầu ra có thêm "cf_spans": list [type, start, end) của các span bị thay (theo vị trí MỚI),
"cf_orig_spans": cùng các span đó theo vị trí trong câu GỐC, và "orig_id" để ghép với câu gốc.
"""
import random

from slu.metrics import strict_spans, value_group

MASK = "<mask>"


def build_pools(train_rows, pool_rows, value_index, min_pool=5):
    """seen pool: giá trị train theo loại. unseen pool: giá trị != seen trong pool_rows (dev) theo loại."""
    seen, unseen = {}, {}
    for r in train_rows:
        for t, a, b in strict_spans(r["tags"]):
            seen.setdefault(t, set()).add(tuple(r["tokens"][a:b]))
    for r in pool_rows:
        for t, a, b in strict_spans(r["tags"]):
            v = tuple(r["tokens"][a:b])
            if value_group(value_index, t, v) != "seen":
                unseen.setdefault(t, set()).add(v)
    unseen = {t: sorted(v) for t, v in unseen.items() if len(v) >= min_pool}
    seen = {t: sorted(v) for t, v in seen.items() if t in unseen}
    return seen, unseen


def _rebuild(r, repl):
    """repl: {(type,a,b): new_value_tokens}. Trả tokens, tags, cf_spans mới."""
    toks, tags, cf = [], [], []
    spans = {(a): (t, a, b) for t, a, b in strict_spans(r["tags"])}
    i = 0
    while i < len(r["tokens"]):
        if i in spans and spans[i] in repl:
            t, a, b = spans[i]
            v = list(repl[spans[i]])
            cf.append([t, len(toks), len(toks) + len(v)])
            toks += v
            tags += ["B-" + t] + ["I-" + t] * (len(v) - 1)
            i = b
        else:
            toks.append(r["tokens"][i])
            tags.append(r["tags"][i])
            i += 1
    return toks, tags, cf


def swap(rows, pools, mode, seed=1234):
    seen, unseen = pools
    pool = seen if mode == "seen" else unseen
    rng = random.Random(f"swap-{seed}")          # cùng seed, cùng thứ tự -> cùng span ở 2 mode
    out = []
    for r in rows:
        repl = {}
        for t, a, b in strict_spans(r["tags"]):
            if t not in unseen:
                continue
            orig = tuple(r["tokens"][a:b])
            k = rng.random()                         # tiêu thụ cùng số lần rng ở cả 2 mode
            cand = [v for v in pool[t] if v != orig]
            if cand:
                repl[(t, a, b)] = cand[int(k * len(cand))]
        if not repl:
            continue
        toks, tags, cf = _rebuild(r, repl)
        out.append({**r, "id": f"{r['id']}-swap{mode}", "orig_id": r["id"], "tokens": toks, "tags": tags,
                    "cf_spans": cf, "cf_orig_spans": [list(s) for s in sorted(repl, key=lambda x: x[1])], "flags": list(r.get("flags", [])) + [f"swap:{mode}"]})
    return out


def mask(rows, mask_token=MASK):
    out = []
    for r in rows:
        sp = strict_spans(r["tags"])
        if not sp:
            continue
        toks, tags, cf = _rebuild(r, {s: [mask_token] for s in sp})
        out.append({**r, "id": f"{r['id']}-mask", "orig_id": r["id"], "tokens": toks, "tags": tags,
                    "cf_spans": cf, "cf_orig_spans": [list(x) for x in sp], "flags": list(r.get("flags", [])) + ["mask"]})
    return out


def cf_recall(rows, pred_tags):
    """Recall trên đúng các span bị thay/che (cf_spans), span exact + đúng loại."""
    hit = tot = 0
    for r, p in zip(rows, pred_tags):
        ps = set(strict_spans(p))
        for t, a, b in r.get("cf_spans", []):
            tot += 1
            hit += (t, a, b) in ps
    return hit / tot if tot else None, tot
