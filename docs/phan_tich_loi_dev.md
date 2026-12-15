# Phân tích lỗi trên dev (nguồn cho chương 5)

> Sinh bởi `scripts/error_analysis_dev.py` ngày 15/12/2026. **Chỉ đọc dev**, không đọc test. 3 seed (42, 43, 44), số cộng dồn qua seed.
> Chạy lại: `python -I -X utf8 scripts/error_analysis_dev.py`. Cần `data/` và thư mục run, hai thứ này **không có trong repo**. Vì vậy file này giữ lại đầu ra để người viết chương 5 không cần dữ liệu.
> Các khối ở mục 3 là đầu ra nguyên văn của script. Mục 1 và 2 viết tay từ các khối đó.

## 1. Cách đọc

- **F1 khắt khe:** span đúng khi đúng cả biên lẫn loại slot (metric chính của đồ án).
- **F1 nới biên:** span đúng khi đúng loại slot và có chồng lấn với span gold. Dùng làm metric phụ để thấy lỗi biên chiếm bao nhiêu.
- **Phân loại lỗi** tính theo phần trăm trên tổng span gold. "Thừa" là span dự đoán không có trong gold, nên các phần trăm cộng lại vượt 100%.
- Nhóm giá trị: `seen` (giá trị đã gặp ở train), `partial` (gặp một phần), `new` (chưa gặp).

## 2. Điều rút ra

Số lấy từ các khối ở mục 3. Ba mô hình: BiLSTM (`b1_bilstm_wd`), XLM-R (`b2_xlmr`), XLM-R + A + B (`g4_b2_sub0.5_noise0.5`).

1. **Lỗi còn lại chủ yếu là lỗi biên span.** F1 nới biên cao hơn F1 khắt khe 4,61 / 4,29 / 4,11 điểm (BiLSTM / XLM-R / XLM-R + A + B). Khoảng cách gần như không đổi giữa các kiến trúc.
2. **Phần lớn lỗi biên chỉ lệch đúng 1 token ở mép:** 69% (BiLSTM), 77% (XLM-R), 78% (XLM-R + A + B). Các token hay bị lệch là từ chỉ đơn vị: *bữa, người, ngày, đi, hạng, lịch, vé*.
3. **Headroom nằm ở miền trợ lý ảo.** Với XLM-R + A + B: miền nhà thông minh 99,0, miền trợ lý ảo 86,0.
4. **Lỗi tăng theo độ lạ của giá trị.** Với XLM-R + A + B: nhóm `seen` sai 6,2%, `partial` 23,8%, `new` 33,8%.
5. **Slot yếu nhất:** `keyword_time_at`, `repeat`, `keyword`, `event`. Nhầm loại phổ biến nhất: `time_at` với `event_time_at`.
6. **Intent sai ít** (147/4.245 = 3,5% với XLM-R + A + B) và dồn vào các cặp gần nghĩa: *hỏi thông tin* với *tra cứu lịch*, *bật thiết bị* với *mở thiết bị*.
7. **Ràng buộc intent → slot có trần lợi ích thấp:** chỉ 50/906 (5,5%) span sai của XLM-R + A + B có loại slot chưa từng đi cùng intent được dự đoán ở train.
8. **Quy ước gán nhãn không nhất quán, là một lý do khiến lỗi biên khó giảm:**
   - "X giờ <buổi>": buổi nằm trong span 24 lần, ngoài span 12 lần ở train; ở dev là 4 và 6. Chỉ 10 trường hợp ở dev (Fisher p = 0,16), nên **chưa đủ để nói quy ước đảo chiều**.
   - `number_of_passengers`: "người" nằm trong span 1/101 lần (1%) ở train và 4/27 (15%) ở dev (Fisher p = 0,007). Đây là bằng chứng rõ hơn về trôi quy ước giữa train và dev.

**Lưu ý khi viết:** các token và quy ước được đếm ở mục 2.8 do nhóm chọn **sau khi xem lỗi**, nên đây là phân tích khám phá, không phải giả thuyết đặt trước. Phân tích chỉ dùng dev.

## 3. Đầu ra nguyên văn của script

### b2_xlmr  (3 seed, dev orig, cộng dồn qua seed)

```text
Slot F1 khắt khe = 88.77 | nới biên = 93.06 | chênh = 4.29
Phân loại lỗi (% trên 8028 span gold):
   đúng                           7175 ( 89.4%)
   đúng loại, sai biên             347 (  4.3%)
   thừa (span không có thật)       263 (  3.3%)
   đúng biên, sai loại             239 (  3.0%)
   bỏ sót hoàn toàn                164 (  2.0%)
   sai cả biên lẫn loại            103 (  1.3%)
Tỉ lệ lỗi theo nhóm giá trị: {'seen': '6.5% của 2154/seed', 'partial': '25.4% của 442/seed', 'new': '40.0% của 80/seed'}
Lỗi 'đúng loại, sai biên' theo nhóm: {'seen': '2.5%', 'partial': '12.5%', 'new': '8.8%'}
Lệch biên cùng loại: 362; lệch đúng 1 token ở mép: 279 (77%); token: [('bữa', 30), ('người', 26), ('ngày', 24), ('đi', 15), ('hạng', 14), ('lịch', 13), ('vé', 9), ('ăn', 8), ('xe', 7), ('sao', 6), ('tối', 5), ('chiều', 5)]
F1 theo miền: {'smarthome': '98.7 (gold/seed=715)', 'assistant': '85.2 (gold/seed=1961)'}
10 loại slot F1 thấp nhất (F1, loại, gold/seed, miss cộng dồn):
    58.8  repeat                 n=  10 miss=15
    60.5  keyword                n=  35 miss=40
    61.9  keyword_time_at        n=  33 miss=39
    62.5  remind_duration        n=  10 miss=10
    69.3  event                  n=  81 miss=67
    73.4  activity               n=  35 miss=36
    74.7  event_time_at          n=  62 miss=43
    75.0  type                   n=  17 miss=12
    76.6  meal                   n=  58 miss=38
    76.8  destination            n=  27 miss=8
Nhầm loại (gold -> pred): [(('event_time_at', 'time_at'), 23), (('time_at', 'event_time_at'), 21), (('dropoff_location', 'pickup_location'), 14), (('repeat', 'remind_duration'), 12), (('time_at', 'delay_duration'), 12), (('activity', 'occasion'), 12), (('delay_duration', 'time_at'), 12), (('time_at', 'keyword_time_at'), 8)]
Intent sai: 161/4245; cặp nhầm: [(('hỏi thông tin', 'tra cứu lịch'), 21), (('bật thiết bị', 'mở thiết bị'), 14), (('đặt vé', 'tra cứu đường đi'), 8), (('gợi ý địa điểm', 'tra cứu đường đi'), 8), (('mở thiết bị', 'bật thiết bị'), 7), (('tắt thiết bị', 'đóng thiết bị'), 7)]
Span sai có loại chưa từng đi cùng intent dự đoán (train), theo seed (sai_loại/tổng_span_sai): ['s42: 20/326', 's43: 20/333', 's44: 19/303']
```

### g4_b2_sub0.5_noise0.5  (3 seed, dev orig, cộng dồn qua seed)

```text
Slot F1 khắt khe = 89.47 | nới biên = 93.58 | chênh = 4.11
Phân loại lỗi (% trên 8028 span gold):
   đúng                           7232 ( 90.1%)
   đúng loại, sai biên             332 (  4.1%)
   thừa (span không có thật)       240 (  3.0%)
   đúng biên, sai loại             211 (  2.6%)
   bỏ sót hoàn toàn                136 (  1.7%)
   sai cả biên lẫn loại            117 (  1.5%)
Tỉ lệ lỗi theo nhóm giá trị: {'seen': '6.2% của 2154/seed', 'partial': '23.8% của 442/seed', 'new': '33.8% của 80/seed'}
Lỗi 'đúng loại, sai biên' theo nhóm: {'seen': '2.3%', 'partial': '12.5%', 'new': '8.3%'}
Lệch biên cùng loại: 343; lệch đúng 1 token ở mép: 266 (78%); token: [('người', 25), ('ngày', 23), ('bữa', 22), ('lịch', 17), ('đi', 13), ('hạng', 11), ('vé', 9), ('tôi', 7), ('ăn', 7), ('sao', 6), ('tối', 5), ('xe', 5)]
F1 theo miền: {'smarthome': '99.0 (gold/seed=715)', 'assistant': '86.0 (gold/seed=1961)'}
10 loại slot F1 thấp nhất (F1, loại, gold/seed, miss cộng dồn):
    59.8  keyword_time_at        n=  33 miss=38
    63.0  repeat                 n=  10 miss=13
    68.5  keyword                n=  35 miss=29
    72.1  event                  n=  81 miss=61
    73.8  type                   n=  17 miss=13
    74.2  remind_duration        n=  10 miss=7
    76.2  destination            n=  27 miss=9
    77.7  occasion               n=  93 miss=59
    78.6  number_of_passengers   n=  39 miss=25
    78.9  event_time_at          n=  62 miss=29
Nhầm loại (gold -> pred): [(('time_at', 'event_time_at'), 25), (('time_at', 'keyword_time_at'), 13), (('time_at', 'delay_duration'), 12), (('event_time_at', 'time_at'), 11), (('keyword_time_at', 'time_at'), 10), (('delay_duration', 'time_at'), 10), (('repeat', 'remind_duration'), 8), (('dropoff_location', 'pickup_location'), 8)]
Intent sai: 147/4245; cặp nhầm: [(('hỏi thông tin', 'tra cứu lịch'), 15), (('bật thiết bị', 'mở thiết bị'), 14), (('mở thiết bị', 'bật thiết bị'), 8), (('tra cứu lịch', 'hỏi thông tin'), 8), (('gợi ý địa điểm', 'tra cứu đường đi'), 7), (('gọi taxi', 'đặt vé'), 6)]
Span sai có loại chưa từng đi cùng intent dự đoán (train), theo seed (sai_loại/tổng_span_sai): ['s42: 14/305', 's43: 20/304', 's44: 16/297']
```

### b1_bilstm_wd  (3 seed, dev orig, cộng dồn qua seed)

```text
Slot F1 khắt khe = 86.72 | nới biên = 91.34 | chênh = 4.61
Phân loại lỗi (% trên 8028 span gold):
   đúng                           6921 ( 86.2%)
   đúng loại, sai biên             368 (  4.6%)
   đúng biên, sai loại             319 (  4.0%)
   bỏ sót hoàn toàn                304 (  3.8%)
   thừa (span không có thật)       216 (  2.7%)
   sai cả biên lẫn loại            116 (  1.4%)
Tỉ lệ lỗi theo nhóm giá trị: {'seen': '8.0% của 2154/seed', 'partial': '33.6% của 442/seed', 'new': '61.2% của 80/seed'}
Lỗi 'đúng loại, sai biên' theo nhóm: {'seen': '2.4%', 'partial': '14.3%', 'new': '10.8%'}
Lệch biên cùng loại: 378; lệch đúng 1 token ở mép: 261 (69%); token: [('bữa', 23), ('ngày', 21), ('người', 21), ('đi', 14), ('lịch', 13), ('hạng', 11), ('vé', 9), ('xe', 8), ('tối', 7), ('ăn', 6), ('sao', 6), ('chiều', 5)]
F1 theo miền: {'smarthome': '98.5 (gold/seed=715)', 'assistant': '82.3 (gold/seed=1961)'}
10 loại slot F1 thấp nhất (F1, loại, gold/seed, miss cộng dồn):
    50.9  keyword_time_at        n=  33 miss=55
    52.0  repeat                 n=  10 miss=17
    52.5  song                   n=  23 miss=37
    60.9  remind_duration        n=  10 miss=9
    63.0  keyword                n=  35 miss=37
    63.2  dropoff_location       n=  24 miss=35
    64.6  activity               n=  35 miss=42
    71.5  event                  n=  81 miss=62
    72.5  weather_time_at        n=  33 miss=24
    73.5  pickup_location        n=  24 miss=11
Nhầm loại (gold -> pred): [(('dropoff_location', 'pickup_location'), 29), (('event_time_at', 'time_at'), 27), (('time_at', 'event_time_at'), 19), (('time_at', 'delay_duration'), 13), (('delay_duration', 'weather_duration'), 13), (('delay_duration', 'time_at'), 13), (('repeat', 'remind_duration'), 12), (('time_at', 'keyword_time_at'), 9)]
Intent sai: 188/4245; cặp nhầm: [(('hỏi thông tin', 'tra cứu lịch'), 18), (('bật thiết bị', 'mở thiết bị'), 14), (('mở thiết bị', 'bật thiết bị'), 9), (('kiểm tra tình trạng thiết bị', 'đóng thiết bị'), 7), (('gợi ý địa điểm', 'tra cứu đường đi'), 7), (('tra công thức nấu ăn', 'đặt đồ ăn'), 7)]
Span sai có loại chưa từng đi cùng intent dự đoán (train), theo seed (sai_loại/tổng_span_sai): ['s42: 24/342', 's43: 20/332', 's44: 22/338']
```

### Quy ước gán nhãn (chỉ train/dev)

```text
  train: {"time_at 'X giờ <buổi>'": {'buổi trong span': 24, 'buổi ngoài span': 12}, 'number_of_servings': {'không có': 16, 'ngay sau span': 88, 'trong span': 3}, 'number_of_passengers': {'không có': 36, 'ngay sau span': 100, 'trong span': 1}, 'rating': {'ngay sau span': 57, 'không có': 15, 'trong span': 5}}
  dev: {"time_at 'X giờ <buổi>'": {'buổi trong span': 4, 'buổi ngoài span': 6}, 'number_of_servings': {'ngay sau span': 39, 'không có': 2, 'trong span': 3}, 'number_of_passengers': {'ngay sau span': 23, 'không có': 12, 'trong span': 4}, 'rating': {'ngay sau span': 23, 'không có': 3, 'trong span': 2}}
```
