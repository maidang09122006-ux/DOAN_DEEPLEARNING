# Ví dụ CRF / Viterbi trên câu dev thật (P0-A3)

Sinh bởi `scripts/viterbi_example.py` từ trọng số B1wd seed 42 (eval mode). Không đọc file test.

## 1. Bỏ CRF lúc giải mã thì sao? (toàn bộ dev, cùng một mô hình) [KC]

Cùng emission E của B1wd; chỉ khác cách giải mã. Đây là **ablation lúc giải mã**, không phải huấn luyện lại mô hình không có CRF (emission đã được học chung với CRF).

| Giải mã | Slot F1 dev | Nhãn I- sai luật IOB2 |
|---|---|---|
| Argmax từng vị trí (bỏ CRF) | 80,97 | 394 |
| Viterbi (có CRF) | 86,73 | 3 |

- 379/1.415 câu có kết quả khác nhau (547/18.304 âm tiết).
- Viterbi sửa đúng 168 câu mà argmax sai; làm hỏng 6 câu mà argmax đúng.

## 2. Câu ví dụ: “tôi sẽ nấu bữa trưa” (id `65cb0ac5b7e66e9bcbf47ad1`)

- Gold: O O O B-meal I-meal
- Argmax từng vị trí: O O O I-meal I-meal  ← nhãn I- đứng sau O, sai luật IOB2
- Viterbi: O O O B-meal I-meal  ← trùng gold

Số đường nhãn có thể: 109^5 ≈ 1.5e+10. Forward/Viterbi chỉ cần cỡ n·K² = 59.405 phép cộng.

### 2a. Emission E (điểm của Linear 256 → 109) trên các nhãn liên quan

| Nhãn | tôi | sẽ | nấu | bữa | trưa |
|---|---|---|---|---|---|
| O | 9,09 | 10,20 | 9,92 | 6,12 | −0,23 |
| B-meal | −2,68 | −3,11 | 0,92 | 7,07 | 9,46 |
| I-meal | −2,06 | −2,47 | 0,67 | 7,35 | 9,69 |

Thứ hạng của nhãn Viterbi trong 109 emission tại từng vị trí: 1, 1, 1, 2, 1 (1 = cao nhất).

### 2b. Tham số CRF trên các nhãn liên quan

| Từ \ sang | O | B-meal | I-meal | end |
|---|---|---|---|---|
| O | 1,20 | 0,83 | −4,71 | 0,59 |
| B-meal | −0,43 | −3,71 | 1,51 | −0,07 |
| I-meal | 0,25 | −2,42 | 0,49 | 0,18 |
| start | 1,01 | 0,00 | −2,08 | |

### 2c. Bảng Viterbi δₜ(j) và backpointer (trong ngoặc: nhãn tốt nhất ở bước trước)

| Nhãn | t = 1 (tôi) | t = 2 (sẽ) | t = 3 (nấu) | t = 4 (bữa) | t = 5 (trưa) | δₙ + end |
|---|---|---|---|---|---|---|
| O | 10,10 | 21,49 (O) | 32,60 (O) | 39,92 (O) | 40,89 (O) | 41,48 |
| B-meal | −2,68 | 7,82 (O) | 23,24 (O) | 40,51 (O) | 50,21 (O) | 50,15 |
| I-meal | −4,14 | 2,91 (O) | 17,45 (O) | 35,24 (O) | 51,71 (B-meal) | 51,89 |

### 2d. Điểm và xác suất (forward algorithm trên đủ 109 nhãn)

| Đường | Điểm s(x, y) | p(y \| x) = exp(s − log Z) |
|---|---|---|
| Viterbi = gold | 51,89 | 0,8444 |
| Argmax từng vị trí | 45,60 | 1.6e-03 |
| log Z | 52,06 | |

## 3. Thêm vài câu dev mà Viterbi sửa được

| Câu | Argmax | Viterbi (= gold) |
|---|---|---|
| tôi muốn nấu canh xương | O O O B-dish_name I-ingredient | O O O B-dish_name I-dish_name |
| tôi muốn đặt vé đến bách khoa | O O O O O B-departure_location I-arrival_location | O O O O O B-arrival_location I-arrival_location |
| trời có mưa giông không | O O B-weather_descriptor B-weather_descriptor O | O O B-weather_descriptor I-weather_descriptor O |

## Kiểm tra

| Kiểm tra | Đạt | Ghi chú |
|---|---|---|
| Viterbi dev F1 = slot_f1 trong metrics.json của run | ✓ | 86.7330 / 86.7330 |
| Viterbi tự viết (đủ 109 nhãn) = crf.decode | ✓ | ['O', 'O', 'O', 'B-meal', 'I-meal'] |
| Viterbi rút gọn = Viterbi đầy đủ | ✓ | ['O', 'O', 'O', 'B-meal', 'I-meal'] |
| Đường Viterbi = nhãn gold | ✓ |  |
| Argmax từng vị trí ≠ gold (ví dụ có ý nghĩa) | ✓ | ['O', 'O', 'O', 'I-meal', 'I-meal'] |
| Forward tự viết: log Z = crf._logZ | ✓ | 52.0598 / 52.0598 |
| Điểm gold tự tính = crf._score | ✓ |  |
| Điểm đường Viterbi ≥ điểm đường argmax | ✓ |  |
| Argmax và Viterbi nằm trong tập rút gọn | ✓ |  |
| Số câu argmax ≠ Viterbi = sửa + làm hỏng + khác (nhất quán) | ✓ |  |
| Các câu thêm (mục 3): Viterbi = gold, argmax ≠ gold | ✓ |  |

**11/11 kiểm tra đạt.**
