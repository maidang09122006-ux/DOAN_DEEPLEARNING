# EDA – VN-SLU (GĐ1, sinh tự động bởi `scripts/eda_vnslu.py`)

## 1. Kích thước sau tiền xử lý
| Split | Số câu | Số token | Số slot (span) | Câu không có slot |
|---|---|---|---|---|
| train | 13,463 | 154,043 | 20,013 | 9 (0.1%) |
| dev | 1,415 | 18,304 | 2,676 | 0 (0.0%) |
| test | 2,401 | 32,945 | 5,252 | 0 (0.0%) |

## 2. Phân bố intent
| Intent | train | dev | test |
|---|---|---|---|
| tắt thiết bị | 1306 | 53 | 80 |
| mở thiết bị | 1298 | 55 | 86 |
| kiểm tra tình trạng thiết bị | 1248 | 46 | 88 |
| bật thiết bị | 1246 | 58 | 91 |
| đóng thiết bị | 1223 | 64 | 96 |
| giảm độ sáng của thiết bị | 1036 | 30 | 56 |
| tăng độ sáng của thiết bị | 912 | 35 | 62 |
| gợi ý phim | 405 | 90 | 180 |
| bật nhạc | 379 | 84 | 176 |
| tra công thức nấu ăn | 370 | 110 | 161 |
| đặt đồ ăn | 351 | 105 | 130 |
| gọi taxi | 349 | 87 | 145 |
| đặt vé | 332 | 76 | 123 |
| tra cứu thời tiết | 316 | 97 | 147 |
| đặt lịch | 279 | 55 | 124 |
| kích hoạt cảnh | 262 | 14 | 39 |
| tăng mức độ của thiết bị | 257 | 11 | 7 |
| xóa lịch | 253 | 64 | 109 |
| gợi ý địa điểm | 252 | 77 | 126 |
| tra cứu đường đi | 252 | 58 | 124 |
| tra cứu lịch | 242 | 54 | 113 |
| giảm mức độ của thiết bị | 235 | 7 | 9 |
| hủy hoạt cảnh | 195 | 18 | 21 |
| hỏi thông tin | 176 | 49 | 76 |
| tăng nhiệt độ của thiết bị | 113 | 6 | 14 |
| giảm nhiệt độ của thiết bị | 69 | 6 | 10 |
| giảm âm lượng của thiết bị | 56 | 3 | 3 |
| tăng âm lượng của thiết bị | 51 | 3 | 5 |

![intent](fig/intent_train.png)

## 3. Slot type: tần suất và intent sử dụng
| Slot | #train | #giá trị khác nhau | Intent dùng nhiều nhất (tối đa 3) |
|---|---|---|---|
| `device` | 8120 | 154 | mở thiết bị (1213), tắt thiết bị (1213), kiểm tra tình trạng thiết bị (1199) |
| `living_space` | 2807 | 134 | mở thiết bị (498), đóng thiết bị (496), bật thiết bị (383) |
| `time_at` | 1396 | 319 | bật thiết bị (160), kiểm tra tình trạng thiết bị (152), tắt thiết bị (135) |
| `target number` | 1239 | 83 | tăng độ sáng của thiết bị (463), giảm độ sáng của thiết bị (445), giảm mức độ của thiết bị (88) |
| `duration` | 535 | 84 | giảm độ sáng của thiết bị (93), tăng độ sáng của thiết bị (85), kích hoạt cảnh (83) |
| `delay_duration` | 500 | 147 | xóa lịch (51), tra cứu thời tiết (50), tra cứu lịch (50) |
| `scene` | 456 | 11 | kích hoạt cảnh (261), hủy hoạt cảnh (195) |
| `changing value` | 395 | 69 | giảm độ sáng của thiết bị (210), tăng độ sáng của thiết bị (130), tăng mức độ của thiết bị (17) |
| `event` | 305 | 88 | xóa lịch (134), đặt lịch (88), tra cứu lịch (83) |
| `location` | 252 | 128 | tra cứu thời tiết (89), đặt đồ ăn (74), tra cứu lịch (55) |
| `occasion` | 230 | 75 | gợi ý địa điểm (108), tra công thức nấu ăn (71), đặt đồ ăn (51) |
| `event_time_at` | 207 | 113 | xóa lịch (98), tra cứu lịch (58), đặt lịch (51) |
| `dish_name` | 172 | 81 | đặt đồ ăn (99), tra công thức nấu ăn (73) |
| `transport_type` | 167 | 55 | đặt vé (97), tra cứu đường đi (70) |
| `meal` | 158 | 41 | đặt đồ ăn (87), tra công thức nấu ăn (71) |
| `number_of_passengers` | 137 | 18 | gọi taxi (78), đặt vé (59) |
| `continuous_duration` | 136 | 70 | bật nhạc (53), gợi ý phim (49), đặt lịch (34) |
| `condition` | 133 | 46 | đặt đồ ăn (82), tra công thức nấu ăn (51) |
| `destination` | 132 | 69 | tra cứu đường đi (132) |
| `genre` | 126 | 78 | gợi ý phim (126) |
| `keyword` | 118 | 31 | hỏi thông tin (112), tra cứu thời tiết (6) |
| `weather_descriptor` | 114 | 47 | tra cứu thời tiết (114) |
| `number_of_servings` | 107 | 18 | đặt đồ ăn (60), tra công thức nấu ăn (47) |
| `brand` | 101 | 22 | gọi taxi (101) |
| `activity` | 97 | 71 | gợi ý địa điểm (97) |
| `singer` | 93 | 36 | bật nhạc (93) |
| `distance` | 92 | 18 | tra cứu đường đi (49), gợi ý địa điểm (43) |
| `dropoff_location` | 89 | 62 | gọi taxi (89) |
| `actor` | 89 | 30 | gợi ý phim (89) |
| `song` | 84 | 52 | bật nhạc (84) |
| `language` | 84 | 15 | gợi ý phim (84) |
| `movie_duration` | 80 | 38 | gợi ý phim (80) |
| `pickup_location` | 78 | 60 | gọi taxi (78) |
| `keyword_time_at` | 78 | 31 | hỏi thông tin (73), tra cứu thời tiết (5) |
| `rating` | 77 | 10 | gợi ý phim (77) |
| `weather_time_at` | 76 | 39 | tra cứu thời tiết (76) |
| `song_genre` | 75 | 19 | bật nhạc (75) |
| `area` | 69 | 36 | gợi ý địa điểm (69) |
| `arrival_location` | 68 | 28 | đặt vé (68) |
| `classes` | 68 | 22 | gọi taxi (68) |
| `departure_location` | 66 | 21 | đặt vé (66) |
| `weather_duration` | 66 | 45 | tra cứu thời tiết (66) |
| `method` | 63 | 22 | tra công thức nấu ăn (63) |
| `type` | 59 | 19 | đặt vé (59) |
| `trend` | 58 | 19 | bật nhạc (58) |
| `participants` | 57 | 34 | tra cứu lịch (39), đặt lịch (18) |
| `ingredient` | 55 | 28 | tra công thức nấu ăn (55) |
| `century` | 54 | 17 | bật nhạc (54) |
| `departure_time_at` | 43 | 30 | đặt vé (43) |
| `cooking_time` | 42 | 21 | tra công thức nấu ăn (42) |
| `travel_duration` | 37 | 26 | tra cứu đường đi (37) |
| `remind_duration` | 29 | 19 | đặt lịch (29) |
| `repeat` | 29 | 20 | đặt lịch (29) |
| `payment_method` | 15 | 7 | đặt vé (15) |

## 4. Độ dài câu (âm tiết) và số slot/câu
| Split | min | median | p95 | max | slot/câu (TB) |
|---|---|---|---|---|---|
| train | 2 | 11 | 19 | 47 | 1.49 |
| dev | 3 | 13 | 21 | 42 | 1.89 |
| test | 2 | 13 | 24 | 60 | 2.19 |

![length](fig/length.png)

## 5. Value shift: nhóm giá trị slot so với train (Taillé et al. 2020)
Tính trên **mỗi lần xuất hiện** của slot (occurrence), không phải giá trị khác nhau.

| Split | seen | partial | new | Câu có ≥1 slot partial/new |
|---|---|---|---|---|
| dev | 2154 (80.5%) | 442 (16.5%) | 80 (3.0%) | 444 (31.4%) |
| test | 3821 (72.8%) | 1142 (21.7%) | 289 (5.5%) | 1006 (41.9%) |

### Theo loại slot (dev), sắp theo tỉ lệ không-seen giảm dần
| Slot | #dev | seen | partial | new | Entity coverage (Fu 2020)* |
|---|---|---|---|---|---|
| `dropoff_location` | 24 | 29% | 71% | 0% | 0.29 |
| `remind_duration` | 10 | 30% | 70% | 0% | 0.30 |
| `departure_time_at` | 13 | 38% | 62% | 0% | 0.38 |
| `repeat` | 10 | 40% | 60% | 0% | 0.40 |
| `pickup_location` | 24 | 42% | 58% | 0% | 0.42 |
| `payment_method` | 13 | 46% | 8% | 46% | 0.46 |
| `travel_duration` | 10 | 50% | 50% | 0% | 0.50 |
| `activity` | 35 | 51% | 37% | 11% | 0.51 |
| `keyword_time_at` | 33 | 52% | 45% | 3% | 0.52 |
| `song` | 23 | 52% | 22% | 26% | 0.52 |
| `genre` | 31 | 55% | 42% | 3% | 0.55 |
| `trend` | 16 | 56% | 44% | 0% | 0.56 |
| `participants` | 35 | 57% | 23% | 20% | 0.57 |
| `weather_time_at` | 33 | 58% | 42% | 0% | 0.58 |
| `continuous_duration` | 55 | 58% | 42% | 0% | 0.58 |
| `movie_duration` | 22 | 59% | 41% | 0% | 0.59 |
| `event_time_at` | 62 | 63% | 37% | 0% | 0.63 |
| `cooking_time` | 19 | 63% | 37% | 0% | 0.63 |
| `weather_duration` | 17 | 65% | 35% | 0% | 0.65 |
| `area` | 27 | 67% | 15% | 19% | 0.67 |
| `destination` | 27 | 70% | 22% | 7% | 0.70 |
| `keyword` | 35 | 71% | 14% | 14% | 0.71 |
| `ingredient` | 25 | 72% | 4% | 24% | 0.72 |
| `location` | 102 | 75% | 21% | 5% | 0.75 |
| `condition` | 53 | 75% | 19% | 6% | 0.75 |
| `time_at` | 234 | 76% | 24% | 0% | 0.76 |
| `number_of_passengers` | 39 | 77% | 21% | 3% | 0.77 |
| `dish_name` | 61 | 80% | 16% | 3% | 0.80 |
| `singer` | 31 | 81% | 0% | 19% | 0.81 |
| `occasion` | 93 | 81% | 18% | 1% | 0.81 |
| `classes` | 27 | 81% | 11% | 7% | 0.81 |
| `actor` | 27 | 81% | 11% | 7% | 0.81 |
| `event` | 81 | 84% | 15% | 1% | 0.84 |
| `delay_duration` | 217 | 84% | 13% | 2% | 0.84 |
| `meal` | 58 | 84% | 16% | 0% | 0.84 |
| `transport_type` | 55 | 85% | 13% | 2% | 0.85 |
| `weather_descriptor` | 35 | 86% | 14% | 0% | 0.86 |
| `brand` | 29 | 86% | 10% | 3% | 0.86 |
| `century` | 23 | 87% | 9% | 4% | 0.87 |
| `method` | 23 | 87% | 9% | 4% | 0.87 |
| `language` | 29 | 90% | 10% | 0% | 0.90 |
| `arrival_location` | 25 | 92% | 4% | 4% | 0.92 |
| `type` | 17 | 94% | 0% | 6% | 0.94 |
| `departure_location` | 19 | 95% | 5% | 0% | 0.95 |
| `living_space` | 148 | 95% | 5% | 0% | 0.95 |
| `number_of_servings` | 44 | 95% | 5% | 0% | 0.95 |
| `distance` | 45 | 96% | 0% | 4% | 0.96 |
| `song_genre` | 24 | 96% | 0% | 4% | 0.96 |
| `target number` | 83 | 96% | 4% | 0% | 0.96 |
| `rating` | 28 | 96% | 4% | 0% | 0.96 |
| `duration` | 31 | 97% | 3% | 0% | 0.97 |
| `device` | 359 | 97% | 3% | 0% | 0.97 |
| `changing value` | 5 | 100% | 0% | 0% | 1.00 |
| `scene` | 32 | 100% | 0% | 0% | 1.00 |

\* Ở đây entity coverage được đơn giản hóa thành tỉ lệ occurrence ở dev có giá trị đã gặp ở train, cùng loại slot.

### Ví dụ giá trị `new` ở dev
- `singer`: «trúc nhân»
- `singer`: «trấn thành»
- `song_genre`: «dân ca»
- `song`: «chiều hôm ấy»
- `singer`: «tóc tiên»
- `song`: «đôi mươi»
- `song`: «getaway car»
- `singer`: «taylor swift»
- `century`: «2019»
- `singer`: «cardi b»
- `song`: «wap»
- `song`: «từ hôm nay»

