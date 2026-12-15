"""Unit test cho slu/metrics.py. Chạy: python -I -X utf8 tests/test_metrics.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seqeval.metrics import f1_score, precision_score, recall_score  # noqa: E402
from seqeval.scheme import IOB2  # noqa: E402

from slu.metrics import build_value_index, evaluate, prf, strict_spans, value_group  # noqa: E402


def test_spans():
    assert strict_spans(["B-a", "I-a", "O", "B-b"]) == [("a", 0, 2), ("b", 3, 4)]
    assert strict_spans(["I-a", "I-a", "O"]) == []                 # I lạc -> bỏ
    assert strict_spans(["B-a", "I-b", "I-b"]) == [("a", 0, 1)]    # I khác loại -> bỏ
    assert strict_spans(["B-a", "B-a"]) == [("a", 0, 1), ("a", 1, 2)]


def test_against_seqeval():
    random.seed(0)
    tags = ["O", "B-x", "I-x", "B-y", "I-y"]
    for _ in range(300):
        n = random.randint(1, 12)
        g = [[random.choice(tags) for _ in range(n)] for _ in range(5)]
        # gold phải hợp lệ để so với seqeval: làm sạch I lạc
        g = [[t if not t.startswith("I-") or (i > 0 and s[i - 1][2:] == t[2:] and s[i - 1] != "O") else "B-" + t[2:]
              for i, t in enumerate(s)] for s in g]
        p = [[random.choice(tags) for _ in range(len(s))] for s in g]
        P, R, F = prf(g, p)
        assert abs(P - precision_score(g, p, mode="strict", scheme=IOB2)) < 1e-9
        assert abs(R - recall_score(g, p, mode="strict", scheme=IOB2)) < 1e-9
        assert abs(F - f1_score(g, p, mode="strict", scheme=IOB2)) < 1e-9


def test_evaluate_by_hand():
    train = [{"tokens": ["bật", "đèn", "bàn"], "tags": ["O", "B-device", "I-device"], "intent": "bật"}]
    idx = build_value_index(train)
    assert value_group(idx, "device", ["đèn", "bàn"]) == "seen"
    assert value_group(idx, "device", ["đèn", "trần"]) == "partial"
    assert value_group(idx, "device", ["quạt"]) == "new"
    gold = [{"tokens": ["bật", "đèn", "bàn"], "tags": ["O", "B-device", "I-device"], "intent": "bật"},
            {"tokens": ["tắt", "quạt"], "tags": ["O", "B-device"], "intent": "tắt"}]
    pred_tags = [["O", "B-device", "I-device"], ["O", "O"]]
    res = evaluate(gold, pred_tags, ["bật", "bật"], value_index=idx)
    assert res["intent_acc"] == 0.5
    assert res["slot_p"] == 1.0 and res["slot_r"] == 0.5
    assert res["utt_acc"] == 0.5
    assert res["recall_by_group"] == {"seen": 1.0, "partial": None, "new": 0.0}
    assert res["f1_utt_all_seen"] == 1.0 and res["f1_utt_has_unseen"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
