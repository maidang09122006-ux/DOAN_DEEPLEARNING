"""Metric dùng chung cho mọi mô hình (GĐ2+).

Quy ước span: IOB2 **strict** (giống seqeval mode='strict'):
  - span chỉ bắt đầu ở B-x; I-x nối tiếp span cùng loại x;
  - I-x lạc (đứng đầu, sau O, hoặc sau loại khác) KHÔNG tạo span -> bị bỏ.
Mọi metric (Slot F1, Utt Acc, recall theo nhóm) dùng chung định nghĩa span này.
"""
from collections import Counter

import numpy as np


def strict_spans(tags):
    """IOB2 strict -> [(type, start, end_exclusive), ...]."""
    spans, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if cur is not None and t == "I-" + cur[0]:
            continue
        if cur is not None:
            spans.append((cur[0], cur[1], i))
            cur = None
        if t.startswith("B-"):
            cur = (t[2:], i)
    return spans


def prf(gold_list, pred_list):
    """Micro P/R/F1 trên span, gold_list/pred_list: list các list tag."""
    tp = n_pred = n_gold = 0
    for g, p in zip(gold_list, pred_list):
        gs, ps = set(strict_spans(g)), set(strict_spans(p))
        tp += len(gs & ps)
        n_pred += len(ps)
        n_gold += len(gs)
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gold if n_gold else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


# ---------- Nhóm giá trị seen / partial / new (Taillé et al. 2020) ----------
def build_value_index(train_rows):
    vals, sylls = {}, {}
    for r in train_rows:
        for t, a, b in strict_spans(r["tags"]):
            v = tuple(r["tokens"][a:b])
            vals.setdefault(t, set()).add(v)
            sylls.setdefault(t, set()).update(v)
    return vals, sylls


def value_group(index, typ, value_tokens):
    vals, sylls = index
    v = tuple(value_tokens)
    if v in vals.get(typ, ()):
        return "seen"
    return "partial" if set(v) & sylls.get(typ, set()) else "new"


def evaluate(gold_rows, pred_tags, pred_intents, value_index=None, domain_fn=None, group_tokens=None):
    """gold_rows: list {tokens, tags, intent}. pred_tags: list list. pred_intents: list str.
    value_index: từ build_value_index(train) -> thêm metric theo seen/partial/new.
    group_tokens: tokens dùng để xác định nhóm (mặc định = tokens của gold_rows). Dùng khi
                  gold_rows là bản bỏ dấu nhưng nhóm phải tính trên bản sạch.
    domain_fn: intent -> tên miền -> thêm Slot F1 theo miền.
    """
    gold_tags = [r["tags"] for r in gold_rows]
    P, R, F = prf(gold_tags, pred_tags)
    res = {"n": len(gold_rows),
           "intent_acc": float(np.mean([p == r["intent"] for p, r in zip(pred_intents, gold_rows)])),
           "slot_p": P, "slot_r": R, "slot_f1": F}
    res["utt_acc"] = float(np.mean([pi == r["intent"] and set(strict_spans(pt)) == set(strict_spans(r["tags"]))
                                    for pi, r, pt in zip(pred_intents, gold_rows, pred_tags)]))
    res["mean_intent_slot"] = (res["intent_acc"] + res["slot_f1"]) / 2

    # theo số slot / câu
    buckets = {}
    for k, r in enumerate(gold_rows):
        n = len(strict_spans(r["tags"]))
        buckets.setdefault("0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "3+", []).append(k)
    res["slot_f1_by_nslots"] = {b: prf([gold_tags[k] for k in idx], [pred_tags[k] for k in idx])[2]
                                for b, idx in sorted(buckets.items())}
    res["n_by_nslots"] = {b: len(idx) for b, idx in sorted(buckets.items())}

    if domain_fn is not None:
        dom = {}
        for k, r in enumerate(gold_rows):
            dom.setdefault(domain_fn(r["intent"]), []).append(k)
        res["slot_f1_by_domain"] = {d: prf([gold_tags[k] for k in idx], [pred_tags[k] for k in idx])[2]
                                    for d, idx in sorted(dom.items())}
        res["intent_acc_by_domain"] = {d: float(np.mean([pred_intents[k] == gold_rows[k]["intent"] for k in idx]))
                                       for d, idx in sorted(dom.items())}

    if value_index is not None:
        toks = group_tokens or [r["tokens"] for r in gold_rows]
        hit, tot = Counter(), Counter()
        has_unseen = []
        for k, (r, pt) in enumerate(zip(gold_rows, pred_tags)):
            ps = set(strict_spans(pt))
            flag = False
            for s in strict_spans(r["tags"]):
                g = value_group(value_index, s[0], toks[k][s[1]:s[2]])
                tot[g] += 1
                hit[g] += s in ps
                flag |= g != "seen"
            has_unseen.append(flag)
        res["recall_by_group"] = {g: (hit[g] / tot[g] if tot[g] else None) for g in ["seen", "partial", "new"]}
        res["n_by_group"] = {g: tot[g] for g in ["seen", "partial", "new"]}
        for name, want in [("f1_utt_all_seen", False), ("f1_utt_has_unseen", True)]:
            idx = [k for k, h in enumerate(has_unseen) if h == want]
            res[name] = prf([gold_tags[k] for k in idx], [pred_tags[k] for k in idx])[2]
            res["n_" + name[3:]] = len(idx)
        res["gap_seen_minus_unseen"] = res["f1_utt_all_seen"] - res["f1_utt_has_unseen"]
    return res


def vnslu_domain(intent: str) -> str:
    """Miền của VN-SLU: điều khiển nhà thông minh (thiết bị + hoạt cảnh) vs trợ lý ảo."""
    return "smarthome" if ("thiết bị" in intent or "cảnh" in intent) else "assistant"
