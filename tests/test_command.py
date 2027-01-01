"""Unit test cho lớp đổi kết quả mô hình thành lệnh thiết bị. Dữ liệu giả, không cần checkpoint.

Chạy:  python -m pytest tests/test_command.py -q
"""
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.command import ACTION, decode_with_confidence, minutes, number, slug, to_command, to_mqtt  # noqa: E402
from slu.crf import CRF  # noqa: E402


def cmd(text, tags, intent, **kw):
    return to_command(text.split(), tags.split(), intent, **kw)


@pytest.mark.parametrize("text,want", [("13%", (13, "%")), ("10 độ c", (10, "C")), ("4", (4, "level")),
                                       ("10 do c", (10, "C"))])
def test_number(text, want):
    assert (number(text)["value"], number(text)["unit"]) == want


def test_number_without_digit():
    assert number("một ít") is None


@pytest.mark.parametrize("text,want", [("9 giờ 24 phút", 564), ("7 giờ rưỡi", 450), ("7 rưỡi", 450), ("8 giờ", 480),
                                       ("8 giờ kém 15", 465), ("17 tiếng 30 phút", 1050), ("45 phút", 45),
                                       ("nửa tiếng", 30), ("9 gio 24 phut", 564), ("7 ruwowix", 450), ("45 phuts", 45),
                                       ("45 p", 45), ("1 giowf 20 phút", 80), ("lúc nào đó", None)])
def test_minutes(text, want):
    assert minutes(text) == want


def test_full_command_and_mqtt():
    tags = ["O", "B-device", "I-device", "O", "B-living_space", "I-living_space", "O", "B-target number", "O",
            "B-time_at", "I-time_at", "I-time_at", "I-time_at"]
    c = to_command("tăng đèn cây ở hành lang lên 13% lúc 9 giờ 24 phút".split(), tags, "tăng độ sáng của thiết bị")
    assert c == {"status": "send", "action": "increase", "quantity": "brightness", "device": "đèn cây",
                 "room": "hành lang", "set_to": {"value": 13, "unit": "%"}, "at_min": 564}
    topic, payload = to_mqtt(c)
    assert topic == "home/hanh_lang/den_cay/set"
    assert json.loads(payload) == {"action": "increase", "quantity": "brightness", "at_min": 564,
                                   "set_to": {"value": 13, "unit": "%"}}


def test_address_ignores_marks_and_telex():
    assert slug("phòng khách") == slug("phong khach") == slug("phongf khachs") == "phong_khach"
    assert slug("đèn ngủ") == slug("ddenf nguR") == "den_ngu"
    assert slug("đèn số 2") != slug("đèn số 3") and slug("wc") == "wc"


def test_repeated_device_kept_once():
    c = cmd("đóng cửa rồi đóng cửa nhé", "O B-device O O B-device O", "đóng thiết bị")
    assert c["device"] == "cửa" and c["room"] is None


@pytest.mark.parametrize("text,tags,field,want", [
    ("tắt quạt sau 30 phút", "O B-device O B-duration I-duration", "after_min", 30),
    ("30 phút nữa tắt quạt", "B-duration I-duration O O B-device", "after_min", 30),
    ("khoảng 30 phút nữa tắt quạt", "O B-duration I-duration O O B-device", "after_min", 30),
    ("tắt quạt trong 30 phút", "O B-device O B-duration I-duration", "for_min", 30),
    ("tắt quạt trong vòng 30 phút nữa", "O B-device O O B-duration I-duration O", "for_min", 30),
    ("tắt quạt lúc 7 giờ tối", "O B-device O B-time_at I-time_at O", "at_min", 19 * 60),
    ("tắt quạt lúc 7 giờ tối", "O B-device O B-time_at I-time_at I-time_at", "at_min", 19 * 60),
    ("tắt quạt lúc 7 gio toi", "O B-device O B-time_at I-time_at O", "at_min", 19 * 60),
    ("lúc 7 giờ tôi tắt quạt", "O B-time_at I-time_at O O B-device", "at_min", 7 * 60),
    ("tắt quạt lúc 7 giờ sáng", "O B-device O B-time_at I-time_at O", "at_min", 7 * 60),
    ("tắt quạt lúc 12 giờ đêm", "O B-device O B-time_at I-time_at O", "at_min", 0),
    ("tắt quạt lúc 1 giờ trưa", "O B-device O B-time_at I-time_at O", "at_min", 13 * 60),
])
def test_time_words_around_the_slot(text, tags, field, want):
    c = cmd(text, tags, "tắt thiết bị")
    assert c[field] == want and len({"after_min", "for_min", "at_min"} & set(c)) == 1


def test_same_state_same_action():
    a = cmd("bật đèn", "O B-device", "bật thiết bị")
    b = cmd("bật đèn", "O B-device", "mở thiết bị")
    assert a == b and a["action"] == "on"
    assert cmd("tắt đèn", "O B-device", "tắt thiết bị") == cmd("tắt đèn", "O B-device", "đóng thiết bị")
    assert a["action"] != cmd("tắt đèn", "O B-device", "tắt thiết bị")["action"]


def test_ask_when_missing_or_unsure():
    c = cmd("tắt giúp tôi", "O O O", "tắt thiết bị")
    assert c["status"] == "ask" and c["why"] == "missing device"
    assert cmd("bật cảnh", "O O", "kích hoạt cảnh")["why"] == "missing scene"
    assert cmd("tắt đèn", "O B-device", "tắt thiết bị", conf=0.4, min_conf=0.5)["why"] == "low confidence"
    assert cmd("tắt đèn", "O B-device", "tắt thiết bị", conf=0.6, min_conf=0.5)["status"] == "send"
    with pytest.raises(AssertionError):
        to_mqtt(c)                                              # chưa chắc thì không được gửi


def test_assistant_intent_never_touches_device():
    assert cmd("bật nhạc", "O B-device", "phát nhạc") == {"status": "none"}


def test_action_covers_every_smarthome_intent():
    """Mọi intent điều khiển trong bảng đều thuộc miền nhà thông minh, và tăng/giảm đi thành cặp."""
    from slu.metrics import vnslu_domain
    assert len(ACTION) == 15 and all(vnslu_domain(i) == "smarthome" for i in ACTION)
    for i in ACTION:
        if i.startswith("tăng"):
            assert i.replace("tăng", "giảm") in ACTION


def test_confidence_matches_brute_force():
    """P(chuỗi nhãn | câu) phải khớp với cách liệt kê mọi chuỗi."""
    torch.manual_seed(0)
    K, lens = 3, [4, 2]
    crf = CRF(K)
    em = torch.randn(2, 4, K)
    mask = torch.tensor([[t < n for t in range(4)] for n in lens])
    logits = torch.randn(2, 5)
    paths, intent, conf = decode_with_confidence(SimpleNamespace(crf=crf), logits, em, mask)
    for b, n in enumerate(lens):
        def score(y):
            s = crf.start[y[0]] + crf.end[y[-1]] + sum(em[b, t, y[t]] for t in range(n))
            return (s + sum(crf.trans[y[t - 1], y[t]] for t in range(1, n))).item()
        every = {y: score(y) for y in itertools.product(range(K), repeat=n)}
        best = max(every, key=every.get)
        p = torch.softmax(torch.tensor(list(every.values())), 0).max().item()
        assert tuple(paths[b]) == best
        assert intent[b] == int(logits[b].argmax())
        assert conf[b] == pytest.approx(p * torch.softmax(logits[b], 0).max().item(), abs=1e-5)
