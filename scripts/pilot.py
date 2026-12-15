"""GĐ1 – Module 3: pilot headroom. CHỈ dùng train (huấn luyện) và dev (đánh giá).

Chạy:  python -I -X utf8 scripts/pilot.py
Mô hình:
  intent : TF-IDF (word 1-2gram + char 2-4gram) + Logistic Regression
  slot   : (1) Gazetteer – tra từ điển giá trị train, khớp dài nhất  -> đo "thuộc lòng"
           (2) CRF đặc trưng thủ công (sklearn-crfsuite)
Đánh giá trên 2 bản dev: clean và no-diacritics (bỏ dấu toàn bộ, mô hình train trên dữ liệu sạch).
Báo: Intent Acc, Slot F1 (seqeval strict IOB2), Utt Acc, recall theo nhóm seen/partial/new,
     F1 trên 2 tập con câu: chỉ-seen vs có >=1 slot partial/new.
Output: docs/pilot_results.json, experiments/log.csv
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn_crfsuite
from scipy.sparse import hstack
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROC, ROOT, log_run, read_jsonl, spans_from_bio, strip_diacritics  # noqa: E402

SEED = 42
train = read_jsonl(PROC / "train.jsonl")
dev = read_jsonl(PROC / "dev.jsonl")
groups = {g["id"]: g["groups"] for g in json.loads((PROC / "value_groups.json").read_text(encoding="utf-8"))["dev"]}


def noisy(rows):
    return [{**r, "tokens": [strip_diacritics(t) for t in r["tokens"]]} for r in rows]


DEVS = {"clean": dev, "no_diacritics": noisy(dev)}


# ---------------- Intent: TF-IDF + LR ----------------
def text(r):
    return " ".join(r["tokens"])


vw = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, token_pattern=r"\S+")
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
Xtr = hstack([vw.fit_transform(map(text, train)), vc.fit_transform(map(text, train))]).tocsr()
ytr = [r["intent"] for r in train]
t0 = time.time()
lr = LogisticRegression(max_iter=2000, C=10, random_state=SEED).fit(Xtr, ytr)
print(f"[intent LR] trained {time.time()-t0:.1f}s")


def predict_intent(rows):
    X = hstack([vw.transform(map(text, rows)), vc.transform(map(text, rows))]).tocsr()
    return list(lr.predict(X))


# ---------------- Slot (1): Gazetteer ----------------
gaz = defaultdict(Counter)
for r in train:
    for t, a, b in spans_from_bio(r["tags"]):
        gaz[tuple(r["tokens"][a:b])][t] += 1
gaz = {k: c.most_common(1)[0][0] for k, c in gaz.items()}
MAXLEN = max(map(len, gaz))


def gazetteer(tokens):
    tags, i = ["O"] * len(tokens), 0
    while i < len(tokens):
        for L in range(min(MAXLEN, len(tokens) - i), 0, -1):
            t = gaz.get(tuple(tokens[i:i + L]))
            if t:
                tags[i] = "B-" + t
                for j in range(i + 1, i + L):
                    tags[j] = "I-" + t
                i += L
                break
        else:
            i += 1
    return tags


# ---------------- Slot (2): CRF ----------------
def shape(w):
    return "".join("d" if c.isdigit() else "a" if c.isalpha() else c for c in w)[:6]


def feats(tokens, i):
    w = tokens[i]
    f = {"b": 1.0, "w": w, "suf2": w[-2:], "pre2": w[:2], "isdigit": w.isdigit(),
         "shape": shape(w), "pct": "%" in w, "len": min(len(w), 6)}
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"w{d}"] = tokens[j]
            f[f"shape{d}"] = shape(tokens[j])
        else:
            f[f"w{d}"] = "<pad>"
    if i > 0:
        f["bi-1"] = tokens[i - 1] + "|" + w
    if i < len(tokens) - 1:
        f["bi+1"] = w + "|" + tokens[i + 1]
    return f


def sent2f(tokens):
    return [feats(tokens, i) for i in range(len(tokens))]


crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150, all_possible_transitions=True)
t0 = time.time()
crf.fit([sent2f(r["tokens"]) for r in train], [r["tags"] for r in train])
print(f"[CRF] trained {time.time()-t0:.1f}s")


# ---------------- Đánh giá ----------------
def evaluate(rows, pred_tags, pred_intent):
    gold_tags = [r["tags"] for r in rows]
    res = {"intent_acc": float(np.mean([p == r["intent"] for p, r in zip(pred_intent, rows)])),
           "slot_f1": f1_score(gold_tags, pred_tags, mode="strict", scheme=IOB2)}
    utt = [p == r["intent"] and set(spans_from_bio(pt)) == set(spans_from_bio(r["tags"]))
           for p, r, pt in zip(pred_intent, rows, pred_tags)]
    res["utt_acc"] = float(np.mean(utt))
    # recall theo nhóm giá trị
    hit, tot = Counter(), Counter()
    for r, pt in zip(rows, pred_tags):
        ps = set(spans_from_bio(pt))
        for s, g in zip(spans_from_bio(r["tags"]), groups[r["id"]]):
            tot[g] += 1
            hit[g] += s in ps
    res["recall_by_group"] = {g: hit[g] / tot[g] for g in ["seen", "partial", "new"]}
    res["n_by_group"] = dict(tot)
    # F1 trên 2 tập con câu
    idx_seen = [k for k, r in enumerate(rows) if all(g == "seen" for g in groups[r["id"]])]
    idx_unseen = [k for k, r in enumerate(rows) if any(g != "seen" for g in groups[r["id"]])]
    for name, idx in [("f1_utt_all_seen", idx_seen), ("f1_utt_has_unseen", idx_unseen)]:
        res[name] = f1_score([gold_tags[k] for k in idx], [pred_tags[k] for k in idx], mode="strict", scheme=IOB2)
    res["n_utt_all_seen"], res["n_utt_has_unseen"] = len(idx_seen), len(idx_unseen)
    return res


results = {}
for dname, rows in DEVS.items():
    pi = predict_intent(rows)
    for mname, fn in [("gazetteer", lambda rs: [gazetteer(r["tokens"]) for r in rs]),
                      ("crf", lambda rs: crf.predict([sent2f(r["tokens"]) for r in rs]))]:
        res = evaluate(rows, fn(rows), pi)
        results[f"{mname}|{dname}"] = res
        log_run("GD1-pilot", f"tfidf-lr+{mname}", "vnslu", f"dev-{dname}", SEED, res)
        rg = res["recall_by_group"]
        print(f"{mname:9s} {dname:13s} intent={res['intent_acc']:.4f} slotF1={res['slot_f1']:.4f} "
              f"utt={res['utt_acc']:.4f} | recall seen={rg['seen']:.3f} partial={rg['partial']:.3f} new={rg['new']:.3f} "
              f"| F1 all-seen utt={res['f1_utt_all_seen']:.4f} has-unseen utt={res['f1_utt_has_unseen']:.4f}")

(ROOT / "docs" / "pilot_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
