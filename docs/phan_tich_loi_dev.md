# Phân tích lỗi trên dev

> Sinh bởi `scripts/error_analysis_dev.py`, bản đầu ngày 15/12/2026, thêm mô hình cuối R4 ngày 27/12/2026. **Chỉ đọc train và dev**, không đọc test. 3 seed (42, 43, 44), số cộng dồn qua seed.
> Chạy lại: `python -I -X utf8 scripts/error_analysis_dev.py`. Cần `data/` và thư mục run, hai thứ này **không có trong repo**, nên file này giữ lại đầu ra.
> Các khối ở mục 3 là đầu ra nguyên văn của script. Mục 1 và 2 viết tay từ các khối đó.

## 1. Cách đọc

- **F1 khắt khe:** span đúng khi đúng cả biên lẫn loại slot (metric chính của đồ án).
- **F1 nới biên:** span đúng khi đúng loại slot và có chồng lấn với span gold. Dùng làm metric phụ để thấy lỗi biên chiếm bao nhiêu.
- **Phân loại lỗi** tính theo phần trăm trên tổng span gold. "Thừa" là span dự đoán không có trong gold, nên các phần trăm cộng lại vượt 100%.
- Nhóm giá trị: `seen` (giá trị đã gặp ở train), `partial` (gặp một phần), `new` (chưa gặp).
- Bốn mô hình: BiLSTM (`b1_bilstm_wd`), XLM-R (`b2_xlmr`), XLM-R + A + B (`g4_b2_sub0.5_noise0.5`, tức R0) và **mô hình cuối R4** (`p04_r4`, là R0 với learning rate riêng cho CRF).

## 2. Điều rút ra

Khi không nói gì thêm, số là của mô hình cuối R4.

**Bảng tóm tắt** (phần trăm trên tổng span gold)

| Loại lỗi | BiLSTM | XLM-R | XLM-R + A + B | **R4** |
|---|---|---|---|---|
| Đúng loại, sai biên | 4,6 | 4,3 | 4,1 | **4,0** |
| Đúng biên, sai loại | 4,0 | 3,0 | 2,6 | **2,8** |
| Bỏ sót hoàn toàn | 3,8 | 2,0 | 1,7 | **1,8** |
| Sai cả biên lẫn loại | 1,4 | 1,3 | 1,5 | **1,2** |
| Thừa (không có trong gold) | 2,7 | 3,3 | 3,0 | **3,0** |

1. **Lỗi còn lại nhiều nhất là lỗi biên span.** F1 nới biên cao hơn F1 khắt khe 4,61 / 4,29 / 4,11 / 3,94 điểm (BiLSTM / XLM-R / XLM-R + A + B / R4). Khoảng cách này gần như không đổi giữa các kiến trúc.
2. **Phần lớn lỗi biên chỉ lệch đúng 1 token ở mép:** 69% ở BiLSTM, 77–78% ở ba mô hình XLM-R. Các token hay bị lệch ở R4: *bữa, người, ngày, lịch, đi, hạng, vé, sao, xe*.
3. **Phần lớn lỗi lệch 1 token gắn với quy ước gán nhãn, không phải do mô hình thiếu khả năng.** Với mỗi lỗi, script đếm xem ở train token đó nằm trong hay ngoài mép của loại slot đó. Trong 249 lỗi của R4:
   - 107 (43%): train lẫn lộn, cả hai cách đều có và cách ít hơn chiếm từ 10%;
   - 97 (39%): gold ở dev ngược với cách gán gần như thống nhất ở train;
   - 18 (7%): train chưa có trường hợp này;
   - 27 (11%): train rõ ràng mà mô hình vẫn sai.

   Đổi ngưỡng 10% thành 5% hoặc 20% thì hai nhóm đầu cộng lại vẫn chiếm 79–87%.
4. **Trần lợi ích của từng hướng sửa.** Slot F1 hiện tại là 89,68. Nếu sửa được hết lỗi lệch 1 token thì lên 92,77; hết lỗi biên 93,62; hết lỗi nhầm loại 92,49. Vì khoảng 80% lỗi lệch 1 token gắn với quy ước gán nhãn, đổi kiến trúc phần đầu ra (ví dụ sang dạng span) khó lấy được phần lớn khoảng này.
5. **Lỗi dồn vào miền trợ lý ảo:** Slot F1 là 98,8 ở miền nhà thông minh và 86,4 ở miền trợ lý ảo.
6. **Lỗi tăng theo độ lạ của giá trị:** `seen` sai 6,4%, `partial` 22,5%, `new` 30,8%. Nhóm `new` chỉ có 80 span mỗi seed nên số này dao động nhiều.
7. **Slot yếu nhất:** `repeat` (61,8), `keyword_time_at` (65,6), `remind_duration` (65,6), `keyword` (66,4), `event` (72,7). Hai loại `repeat` và `remind_duration` chỉ có khoảng 10 span ở dev. Nhầm loại phổ biến nhất: `time_at` với `event_time_at`, cả hai chiều.
8. **Intent sai ít** (155/4.245 = 3,7%) và dồn vào các cặp gần nghĩa: *hỏi thông tin* với *tra cứu lịch*, *bật thiết bị* với *mở thiết bị*.
9. **Ràng buộc intent → slot có trần lợi ích thấp:** chỉ 42/879 (4,8%) span sai có loại slot chưa từng đi cùng intent được dự đoán ở train.
10. **Hai ví dụ về quy ước gán nhãn:**
    - "X giờ <buổi>": buổi nằm trong span 24 lần, ngoài span 12 lần ở train; ở dev là 4 và 6. Chỉ 10 trường hợp ở dev (Fisher p = 0,16), nên **chưa đủ để nói quy ước đảo chiều**.
    - `number_of_passengers`: "người" nằm trong span 1/101 lần (1%) ở train và 4/27 (15%) ở dev (Fisher p = 0,007). Đây là bằng chứng rõ hơn về trôi quy ước giữa train và dev.

11. **Cả ba kiến trúc đều khớp gần hết train, vấn đề là tổng quát hóa.** `scripts/train_dev_gap.py`, 3 seed, train dự đoán ở chế độ eval. Hai mô hình tự cài đo trên cả tập train, XLM-R đo trên mẫu 300 câu train mỗi miền:

    | Mô hình | Miền | Slot F1 train | Slot F1 dev | Chênh |
    |---|---|---|---|---|
    | BiLSTM | nhà thông minh | 99,79 ± 0,02 | 98,52 ± 0,10 | 1,3 |
    | BiLSTM | trợ lý ảo | 98,04 ± 0,69 | 82,35 ± 0,09 | **15,7** |
    | Transformer nhỏ | nhà thông minh | 99,71 ± 0,14 | 98,12 ± 0,25 | 1,6 |
    | Transformer nhỏ | trợ lý ảo | 96,93 ± 1,89 | 81,89 ± 0,30 | **15,0** |
    | XLM-R (B2) | nhà thông minh | 99,78 ± 0,22 | 98,72 ± 0,22 | 1,1 |
    | XLM-R (B2) | trợ lý ảo | 98,34 ± 1,46 | 85,14 ± 0,38 | **13,2** |
    | XLM-R + A + B (R0) | nhà thông minh | 99,67 ± 0,29 | 99,00 ± 0,16 | 0,7 |
    | XLM-R + A + B (R0) | trợ lý ảo | 97,69 ± 0,73 | 86,01 ± 0,16 | **11,7** |

    Miền trợ lý ảo chỉ có 3.956 câu train (29,4%), nhưng mô hình đã khớp chúng. Vì vậy lặp lại các câu này nhiều hơn khi lấy mẫu khó giúp được gì, còn dữ liệu đa dạng hơn (như thay giá trị slot) thì có cơ sở hơn. Hai kỹ thuật A và B thu hẹp khoảng cách ở miền trợ lý ảo từ 13,2 xuống 11,7 điểm, nhưng phần lớn vẫn còn. Mô hình cuối R4 đạt 98,82 ± 0,07 và 86,34 ± 0,38 trên dev ở hai miền; điểm train của nó chưa đo vì trọng số R4 chỉ nằm trên Kaggle.

**Lưu ý khi viết:**
- Các token và quy ước ở mục 2.3 và 2.10 do nhóm chọn **sau khi xem lỗi**, nên đây là phân tích khám phá, không phải giả thuyết đặt trước.
- "Gắn với quy ước gán nhãn" không có nghĩa là nhãn sai. Script chỉ đếm theo token ở mép, không xét ngữ cảnh của câu, và chưa có người kiểm tra lại từng câu.

## 3. Đầu ra nguyên văn của script

### p04_r4  (3 seed, dev orig, cộng dồn qua seed)

```text
Slot F1 khắt khe = 89.68 | nới biên = 93.62 | chênh = 3.94
Phân loại lỗi (% trên 8028 span gold):
   đúng                           7241 ( 90.2%)
   đúng loại, sai biên             318 (  4.0%)
   thừa (span không có thật)       242 (  3.0%)
   đúng biên, sai loại             227 (  2.8%)
   bỏ sót hoàn toàn                145 (  1.8%)
   sai cả biên lẫn loại             97 (  1.2%)
Tỉ lệ lỗi theo nhóm giá trị: {'seen': '6.4% của 2154/seed', 'partial': '22.5% của 442/seed', 'new': '30.8% của 80/seed'}
Lỗi 'đúng loại, sai biên' theo nhóm: {'seen': '2.3%', 'partial': '11.4%', 'new': '8.3%'}
Lệch biên cùng loại: 323; lệch đúng 1 token ở mép: 249 (77%); token: [('bữa', 27), ('người', 21), ('ngày', 19), ('lịch', 15), ('đi', 14), ('hạng', 10), ('vé', 10), ('sao', 10), ('xe', 8), ('tối', 6), ('tôi', 6), ('ăn', 5)]
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 5%): {'train lẫn lộn': '124 (50%)', 'gold dev ngược với train': '92 (37%)', 'train chưa có': '18 (7%)', 'train rõ, mô hình sai': '15 (6%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 10%): {'train lẫn lộn': '107 (43%)', 'gold dev ngược với train': '97 (39%)', 'train rõ, mô hình sai': '27 (11%)', 'train chưa có': '18 (7%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 20%): {'gold dev ngược với train': '120 (48%)', 'train lẫn lộn': '78 (31%)', 'train rõ, mô hình sai': '33 (13%)', 'train chưa có': '18 (7%)'}
Trần Slot F1 nếu sửa hết loại lỗi: {'lệch 1 token': '92.77', 'đúng biên, sai loại': '92.49', 'đúng loại, sai biên': '93.62'}
F1 theo miền: {'smarthome': '98.8 (gold/seed=715)', 'assistant': '86.4 (gold/seed=1961)'}
10 loại slot F1 thấp nhất (F1, loại, gold/seed, miss cộng dồn):
    61.8  repeat                 n=  10 miss=13
    65.6  keyword_time_at        n=  33 miss=38
    65.6  remind_duration        n=  10 miss=9
    66.4  keyword                n=  35 miss=34
    72.7  event                  n=  81 miss=54
    73.5  type                   n=  17 miss=15
    77.4  event_time_at          n=  62 miss=39
    78.6  number_of_passengers   n=  39 miss=25
    79.2  activity               n=  35 miss=25
    79.5  departure_time_at      n=  13 miss=10
Nhầm loại (gold -> pred): [(('event_time_at', 'time_at'), 21), (('time_at', 'event_time_at'), 19), (('time_at', 'delay_duration'), 14), (('dropoff_location', 'pickup_location'), 12), (('keyword_time_at', 'time_at'), 12), (('repeat', 'remind_duration'), 11), (('delay_duration', 'time_at'), 11), (('delay_duration', 'weather_duration'), 10)]
Intent sai: 155/4245; cặp nhầm: [(('hỏi thông tin', 'tra cứu lịch'), 18), (('bật thiết bị', 'mở thiết bị'), 17), (('gợi ý địa điểm', 'tra cứu đường đi'), 9), (('tra cứu lịch', 'hỏi thông tin'), 9), (('mở thiết bị', 'bật thiết bị'), 7), (('gọi taxi', 'đặt vé'), 7)]
Span sai có loại chưa từng đi cùng intent dự đoán (train), theo seed (sai_loại/tổng_span_sai): ['s42: 8/289', 's43: 14/295', 's44: 20/295']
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
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 5%): {'train lẫn lộn': '118 (44%)', 'gold dev ngược với train': '93 (35%)', 'train rõ, mô hình sai': '29 (11%)', 'train chưa có': '26 (10%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 10%): {'train lẫn lộn': '111 (42%)', 'gold dev ngược với train': '99 (37%)', 'train rõ, mô hình sai': '30 (11%)', 'train chưa có': '26 (10%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 20%): {'gold dev ngược với train': '121 (45%)', 'train lẫn lộn': '83 (31%)', 'train rõ, mô hình sai': '36 (14%)', 'train chưa có': '26 (10%)'}
Trần Slot F1 nếu sửa hết loại lỗi: {'lệch 1 token': '92.75', 'đúng biên, sai loại': '92.08', 'đúng loại, sai biên': '93.58'}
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
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 5%): {'train lẫn lộn': '125 (45%)', 'gold dev ngược với train': '85 (30%)', 'train rõ, mô hình sai': '45 (16%)', 'train chưa có': '24 (9%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 10%): {'train lẫn lộn': '118 (42%)', 'gold dev ngược với train': '92 (33%)', 'train rõ, mô hình sai': '45 (16%)', 'train chưa có': '24 (9%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 20%): {'gold dev ngược với train': '112 (40%)', 'train lẫn lộn': '83 (30%)', 'train rõ, mô hình sai': '60 (22%)', 'train chưa có': '24 (9%)'}
Trần Slot F1 nếu sửa hết loại lỗi: {'lệch 1 token': '92.19', 'đúng biên, sai loại': '91.73', 'đúng loại, sai biên': '93.06'}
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
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 5%): {'train lẫn lộn': '110 (42%)', 'gold dev ngược với train': '82 (31%)', 'train chưa có': '41 (16%)', 'train rõ, mô hình sai': '28 (11%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 10%): {'train lẫn lộn': '104 (40%)', 'gold dev ngược với train': '88 (34%)', 'train chưa có': '41 (16%)', 'train rõ, mô hình sai': '28 (11%)'}
   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ 20%): {'gold dev ngược với train': '109 (42%)', 'train lẫn lộn': '65 (25%)', 'train rõ, mô hình sai': '46 (18%)', 'train chưa có': '41 (16%)'}
Trần Slot F1 nếu sửa hết loại lỗi: {'lệch 1 token': '89.99', 'đúng biên, sai loại': '90.72', 'đúng loại, sai biên': '91.34'}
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
