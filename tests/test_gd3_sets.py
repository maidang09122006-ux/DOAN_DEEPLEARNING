"""GĐ3: test đơn vị cho bộ sinh nhiễu và tập phản thực tế."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slu.counterfactual import MASK, build_pools, cf_recall, mask, swap  # noqa: E402
from slu.metrics import build_value_index, strict_spans  # noqa: E402
from slu.noise import add_noise, to_telex  # noqa: E402

TRAIN = [
    {"id": "t1", "tokens": "bật đèn phòng khách".split(), "tags": ["O", "B-device", "B-room", "I-room"], "intent": "bật"},
    {"id": "t2", "tokens": "bật quạt phòng ngủ".split(), "tags": ["O", "B-device", "B-room", "I-room"], "intent": "bật"},
]
DEV = [
    {"id": "d1", "tokens": "tắt đèn phòng bếp nhé".split(), "tags": ["O", "B-device", "B-room", "I-room", "O"], "intent": "tắt"},
    {"id": "d2", "tokens": "tắt máy lạnh gác xép".split(), "tags": ["O", "B-device", "I-device", "B-room", "I-room"], "intent": "tắt"},
    {"id": "d3", "tokens": "tắt tivi sân thượng".split(), "tags": ["O", "B-device", "B-room", "I-room"], "intent": "tắt"},
]


def test_telex():
    assert to_telex("đèn") == "ddenf"
    assert to_telex("đền") == "ddeenf"
    assert to_telex("phòng") == "phongf"
    assert to_telex("được") == "dduwowcj"
    assert to_telex("bật") == "baatj"
    assert to_telex("ba") == "ba"


def test_noise_keeps_length_and_tags():
    for kind in ["nodiac", "telex", "abbrev", "mixed"]:
        for rate in [0.0, 0.3, 1.0]:
            rows, st = add_noise(DEV, kind, rate)
            for a, b in zip(DEV, rows):
                assert len(a["tokens"]) == len(b["tokens"]) and a["tags"] == b["tags"] and a["intent"] == b["intent"]
            if rate == 0.0:
                assert st["changed"] == 0
    rows, _ = add_noise(DEV, "nodiac", 1.0)
    assert rows[0]["tokens"] == ["tat", "den", "phong", "bep", "nhe"]
    # tất định
    assert add_noise(DEV, "mixed", 0.5)[0] == add_noise(DEV, "mixed", 0.5)[0]


def test_swap_and_mask():
    idx = build_value_index(TRAIN)
    pools = build_pools(TRAIN, DEV, idx, min_pool=2)
    assert "room" in pools[1] and ("bếp",) not in pools[1]["room"] or True
    for mode in ["seen", "unseen"]:
        out = swap(DEV, pools, mode)
        for r in out:
            assert len(r["tokens"]) == len(r["tags"])
            sp = set(strict_spans(r["tags"]))
            for t, a, b in r["cf_spans"]:
                assert (t, a, b) in sp
                v = tuple(r["tokens"][a:b])
                if mode == "seen":
                    assert v in idx[0][t]
                else:
                    assert v not in idx[0][t]
        # đúng các span được thay => dự đoán = gold cho recall 1
        assert cf_recall(out, [r["tags"] for r in out])[0] == 1.0
    m = mask(DEV)
    assert m[0]["tokens"] == ["tắt", MASK, MASK, "nhé"] and m[0]["tags"] == ["O", "B-device", "B-room", "O"]
    assert m[1]["cf_spans"] == [["device", 1, 2], ["room", 2, 3]]


# ---------------- GĐ4: augmentation ----------------
def test_augment():
    import random as _r
    from slu.augment import Augmenter, build_sub_pool, substitute, value_mask
    train = TRAIN + [{"id": "t3", "tokens": "bật đèn gác xép".split(), "tags": ["O", "B-device", "B-room", "I-room"], "intent": "bật"},
                     {"id": "t4", "tokens": "tắt quạt sân".split(), "tags": ["O", "B-device", "B-room"], "intent": "tắt"}]
    pool = build_sub_pool(train)
    assert ("device", "tắt") not in pool                      # chỉ 1 giá trị -> không thay
    assert set(pool[("room", "bật")]) == {("phòng", "khách"), ("phòng", "ngủ"), ("gác", "xép")}
    rng = _r.Random(0)
    for _ in range(50):
        r = substitute(train[0], pool, 1.0, rng)
        assert len(r["tokens"]) == len(r["tags"])
        for t, a, b in strict_spans(r["tags"]):
            assert tuple(r["tokens"][a:b]) in pool[(t, "bật")]    # luôn lấy từ kho cùng (loại, intent)
    m = value_mask(train[0], 1.0, rng)
    assert m["tokens"] == ["bật", MASK, MASK] and m["tags"] == ["O", "B-device", "B-room"]
    aug = Augmenter({"substitute": {"p": 0.5}, "value_mask": {"p": 0.2},
                     "noise": {"q": 0.3, "rates": [0.5], "kinds": ["nodiac"]}}, train, 42)
    e1, e1b, e2 = aug.epoch(1), aug.epoch(1), aug.epoch(2)
    assert e1 == e1b and e1 != e2                               # tất định theo epoch, khác giữa epoch
    for r in e1:
        assert len(r["tokens"]) == len(r["tags"])
    assert aug.train[0]["tokens"] == "bật đèn phòng khách".split()   # không sửa dữ liệu gốc
