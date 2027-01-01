"""Đổi kết quả của mô hình thành lệnh cho thiết bị nhà thông minh.

Mô hình trả về intent, nhãn IOB2 và độ tin cậy; thiết bị thì cần một lệnh có cấu trúc. to_command() nối hai phần đó.
Trường "status" của lệnh cho biết hệ thống nên làm gì:
  "send"  đủ thông tin và đủ tin cậy: gửi lệnh cho thiết bị
  "ask"   thiếu tên thiết bị (hoặc tên cảnh), hoặc độ tin cậy dưới ngưỡng: hỏi lại người dùng, chưa làm gì
  "none"  câu thuộc miền trợ lý ảo, không điều khiển thiết bị
"""
import json
import re

import torch

from slu.data import strip_diacritics_token
from slu.metrics import strict_spans

# intent -> (hành động, đại lượng cần chỉnh). Với cùng một thiết bị, "bật" và "mở" dẫn tới cùng một trạng thái,
# "tắt" và "đóng" cũng vậy, nên mỗi cặp là một hành động.
ACTION = {
    "bật thiết bị": ("on", None), "mở thiết bị": ("on", None),
    "tắt thiết bị": ("off", None), "đóng thiết bị": ("off", None),
    "kiểm tra tình trạng thiết bị": ("status", None),
    "kích hoạt cảnh": ("scene_on", None), "hủy hoạt cảnh": ("scene_off", None),
}
for _vi, _en in (("độ sáng", "brightness"), ("mức độ", "level"), ("nhiệt độ", "temperature"), ("âm lượng", "volume")):
    ACTION[f"tăng {_vi} của thiết bị"] = ("increase", _en)
    ACTION[f"giảm {_vi} của thiết bị"] = ("decrease", _en)


def plain(text):
    """Chữ thường, bỏ dấu và bỏ cả phím dấu của Telex: 'rưỡi', 'ruoi', 'ruwowix' đều thành ['ruoi'].

    Âm tiết tiếng Việt không kết thúc bằng s, f, r, x, j và không có dd, aw, ow, uw, nên các phím này chỉ có thể là dấu.
    """
    out = []
    for w in re.findall(r"[a-z]+|\d+", strip_diacritics_token(text.lower())):
        w = re.sub(r"(?<=[a-z])[sfrxj]$", "", w).replace("dd", "d")
        out.append(re.sub(r"(?<=[aou])w|([aeo])(?=\1)", "", w))
    return out


def number(text):
    """'13%' -> 13 %;  '10 độ c' -> 10 C;  '4' -> 4 level.  Không có chữ số -> None."""
    m = re.search(r"\d+", text)
    if m is None:
        return None
    return {"value": int(m.group()), "unit": "%" if "%" in text else "C" if "do" in plain(text) else "level"}


def minutes(text):
    """Giờ trong ngày hoặc khoảng thời gian -> số phút.

    '9 giờ 24 phút' -> 564;  '7 giờ rưỡi' -> 450;  '8 giờ kém 15' -> 465;  '45 phút' -> 45;  'nửa tiếng' -> 30.
    """
    words = plain(text)
    n = [int(w) for w in words if w.isdigit()]
    if not n:
        return 30 if "nua" in words else None
    if len(n) == 1:
        return n[0] if "phut" in words or "p" in words else n[0] * 60 + (30 if "ruoi" in words else 0)
    return n[0] * 60 + (-n[1] if "kem" in words else n[1])


def to_24h(minute, word):
    """'7 giờ' đi với 'tối' -> 19 giờ. Trong VN-SLU, buổi đứng ngay sau slot giờ chứ không nằm trong slot."""
    part, hour = "".join(plain(word)), minute // 60
    if part == "dem" and hour == 12:
        return minute - 720
    late = (part in ("chieu", "toi") and word not in ("tôi", "tooi") and hour < 12
            or part == "trua" and hour < 4 or part == "dem" and 6 <= hour < 12)
    return minute + 720 if late else minute


def to_command(tokens, tags, intent, conf=1.0, min_conf=0.0):
    """Kết quả của mô hình cho một câu -> dict lệnh. min_conf là ngưỡng tin cậy: thấp hơn thì hỏi lại."""
    if intent not in ACTION:
        return {"status": "none"}
    action, quantity = ACTION[intent]
    slot, where = {}, {}
    for typ, a, b in strict_spans(tags):
        if typ not in slot:                             # người nói lặp lại tên thiết bị thì chỉ cần lần đầu
            slot[typ], where[typ] = " ".join(tokens[a:b]), (a, b)

    def beside(typ):
        """Hai từ ngay trước slot (đã bỏ dấu), từ cuối của slot và từ ngay sau slot."""
        a, b = where[typ]
        return [w for x in tokens[max(0, a - 2):a] for w in plain(x)], tokens[b - 1], tokens[b] if b < len(tokens) else ""
    target = "scene" if action.startswith("scene") else "device"
    cmd = {"status": "send", "action": action, "quantity": quantity, target: slot.get(target),
           "room": slot.get("living_space")}
    if "target number" in slot:
        cmd["set_to"] = number(slot["target number"])
    if "changing value" in slot:
        cmd["change_by"] = number(slot["changing value"])
    if "time_at" in slot and (at := minutes(slot["time_at"])) is not None:
        _, last, after = beside("time_at")
        cmd["at_min"] = to_24h(to_24h(at, last), after)          # số phút tính từ 0 giờ
    if "duration" in slot:
        # cùng một loại slot, nhưng "sau 30 phút" và "30 phút nữa" là chờ, còn "trong 30 phút (nữa)" là kéo dài
        before, _, after = beside("duration")
        wait = before[-1:] == ["sau"] or plain(after) == ["nua"] and "trong" not in before
        cmd["after_min" if wait else "for_min"] = minutes(slot["duration"])
    if cmd[target] is None:
        cmd.update(status="ask", why=f"missing {target}")
    elif conf < min_conf:
        cmd.update(status="ask", why="low confidence")
    return cmd


@torch.no_grad()
def decode_with_confidence(model, intent_logits, emissions, mask):
    """Viterbi kèm độ tin cậy P(intent | câu) · P(chuỗi nhãn | câu); xác suất chuỗi nhãn lấy từ chính CRF."""
    crf = model.crf
    paths = crf.decode(emissions, mask)
    tags = torch.zeros(mask.shape, dtype=torch.long, device=emissions.device)
    for i, p in enumerate(paths):
        tags[i, :len(p)] = torch.tensor(p, device=emissions.device)
    p_tags = torch.exp(crf._score(emissions, tags, mask) - crf._logZ(emissions, mask))
    p_intent, intent = torch.softmax(intent_logits, dim=-1).max(dim=-1)
    return paths, intent.tolist(), (p_intent * p_tags).tolist()


def slug(text):
    """'phòng khách', 'phong khach' và 'phongf khachs' đều cho 'phong_khach'"""
    return "_".join(plain(text))


def to_mqtt(cmd, home="home"):
    """Lệnh có status "send" -> (topic, payload) của MQTT, giao thức nhắn tin phổ biến giữa các thiết bị IoT."""
    assert cmd["status"] == "send"
    topic = "/".join([home, slug(cmd["room"] or "any"), slug(cmd.get("device") or cmd["scene"]),
                      "get" if cmd["action"] == "status" else "set"])
    skip = ("status", "device", "scene", "room")
    return topic, json.dumps({k: v for k, v in cmd.items() if k not in skip and v is not None}, ensure_ascii=False)
