"""B0: TF-IDF + Logistic Regression (intent) + CRF đặc trưng thủ công (slot). Giống pilot GĐ1."""
import sklearn_crfsuite
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def _shape(w):
    return "".join("d" if c.isdigit() else "a" if c.isalpha() else c for c in w)[:6]


def _feats(tokens, i):
    w = tokens[i]
    f = {"b": 1.0, "w": w, "suf2": w[-2:], "pre2": w[:2], "isdigit": w.isdigit(),
         "shape": _shape(w), "pct": "%" in w, "len": min(len(w), 6)}
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"w{d}"] = tokens[j]
            f[f"shape{d}"] = _shape(tokens[j])
        else:
            f[f"w{d}"] = "<pad>"
    if i > 0:
        f["bi-1"] = tokens[i - 1] + "|" + w
    if i < len(tokens) - 1:
        f["bi+1"] = w + "|" + tokens[i + 1]
    return f


def _sent(tokens):
    return [_feats(tokens, i) for i in range(len(tokens))]


class ClassicJoint:
    def __init__(self, cfg, seed):
        m = cfg["model"]
        self.vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+")
        self.vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.lr = LogisticRegression(max_iter=2000, C=m.get("lr_C", 10), random_state=seed)
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=m.get("c1", 0.05), c2=m.get("c2", 0.05),
                                        max_iterations=m.get("max_iter", 150), all_possible_transitions=True)

    def _X(self, rows, fit=False):
        txt = [" ".join(r["tokens"]) for r in rows]
        if fit:
            return hstack([self.vw.fit_transform(txt), self.vc.fit_transform(txt)]).tocsr()
        return hstack([self.vw.transform(txt), self.vc.transform(txt)]).tocsr()

    def fit(self, train):
        self.lr.fit(self._X(train, fit=True), [r["intent"] for r in train])
        self.crf.fit([_sent(r["tokens"]) for r in train], [r["tags"] for r in train])

    def predict(self, rows):
        return list(self.crf.predict([_sent(r["tokens"]) for r in rows])), list(self.lr.predict(self._X(rows)))
