# GĐ1: Kết quả pilot và Gate G1 (08/12/2026)

- Mô hình chỉ huấn luyện trên **train** và đánh giá trên **dev**. **Chưa mở test.**
- Seed 42. Số liệu gốc nằm ở `docs/pilot_results.json` và `experiments/log.csv`.
- Chạy lại bằng các lệnh:
  - `python -I -X utf8 scripts/prepare_vnslu.py`
  - `python -I -X utf8 scripts/eda_vnslu.py`
  - `python -I -X utf8 scripts/pilot.py`

## 1. Tiền xử lý [KC]
| Split | Câu gốc | Giữ lại | Ghi chú |
|---|---|---|---|
| train | 13.501 | 13.463 | Bỏ 38 câu có nhãn lệch với câu gốc (E1) |
| dev | 1.419 | 1.415 | Bỏ 4 câu |
| test | 2.401 | 2.401 | Giữ nguyên, gắn cờ 7 câu lỗi (E1) |

- Sau khi gộp tên slot: **28 intent, 54 slot type**. Mọi intent và slot ở dev/test đều có trong train.
- **E4 đã quyết:** `genre` chỉ xuất hiện trong intent *gợi ý phim*, còn `song_genre` chỉ xuất hiện trong *bật nhạc*. Hai slot này thuộc hai miền khác nhau nên **giữ riêng, không gộp**.

## 2. Kết quả pilot trên dev

| Mô hình slot | Dev | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | F1 câu chỉ có seen | F1 câu có partial/new |
|---|---|---|---|---|---|---|---|---|---|
| Gazetteer | sạch | 95,9 | 53,2 | 16,6 | 81,4 | 0,0 | 0,0 | 67,7 | 25,3 |
| **CRF** | sạch | 95,9 | **80,1** | 62,1 | **85,5** | **48,9** | **22,5** | **88,7** | **63,1** |
| Gazetteer | bỏ dấu | 35,8 | 11,5 | 1,1 | 13,2 | 0,0 | 0,0 | 14,9 | 5,2 |
| CRF | bỏ dấu | 35,8 | 22,6 | 3,4 | 16,8 | 11,1 | 5,0 | 24,6 | 18,9 |

- Intent dùng chung một mô hình TF-IDF + LR, nên cột Intent Acc giống nhau giữa hai dòng cùng phiên bản dev.
- Ở dev có 2.154 slot seen, 442 partial và 80 new. Có 971 câu chỉ chứa slot seen và 444 câu có ít nhất một slot partial hoặc new.

**Cách hiểu 3 nhóm (ví dụ lấy từ dev):**
- **seen:** giá trị đã có ở train, cùng loại slot, ví dụ `device` = «điều hòa».
- **partial:** giá trị chưa có ở train nhưng có âm tiết trùng. Ví dụ một mốc thời gian chưa gặp như «13 giờ 26 phút» vẫn trùng chữ «giờ», «phút» với các giá trị `time_at` ở train.
- **new:** không trùng âm tiết nào, ví dụ `singer` = «trúc nhân», `song` = «getaway car».

## 3. Gate G1: **ĐẠT** [KC trên dev]
Ngưỡng đặt ra: Slot F1 ở nhóm unseen thấp hơn nhóm seen từ 5 điểm trở lên. Kết quả thực tế vượt xa ngưỡng này:
- **Trục A (value shift):**
  - CRF nhận đúng 85,5% slot seen, nhưng chỉ 48,9% slot partial và 22,5% slot new.
  - Slot F1 trên câu chỉ có giá trị seen là 88,7, trên câu có giá trị chưa gặp là 63,1, **chênh 25,6 điểm**.
  - Gazetteer chỉ đạt 53,2 Slot F1. Như vậy "thuộc lòng" chỉ giải thích được một phần, CRF đã tận dụng thêm ngữ cảnh.
- **Trục B (mất dấu):** với mô hình dùng đặc trưng từ vựng huấn luyện trên dữ liệu sạch, mất dấu gần như làm sụp đổ cả intent (95,9 → 35,8) lẫn slot (80,1 → 22,6). Trục B cũng có headroom lớn, nên có thể **nâng lên làm trục lõi thứ hai** [ĐX].

**Lưu ý [ĐX]:** đây mới là mô hình cổ điển. Theo Taillé et al. 2020, embedding theo ngữ cảnh (XLM-R) sẽ thu hẹp khoảng chênh ở nhóm unseen, và mô hình subword hoặc mức ký tự có thể ít sụp đổ hơn khi mất dấu. Đo xem khoảng chênh còn lại bao nhiêu với từng loại inductive bias **chính là RQ1**. Pilot chỉ chứng minh rằng bài toán có headroom để nghiên cứu.

## 4. Phát hiện mới từ EDA: shift không chỉ nằm ở giá trị slot [KC]
- **Phân bố intent khác nhau giữa các split (label shift):**
  - Ở train, 7 intent điều khiển thiết bị chiếm khoảng 61%.
  - Dev và test có nhiều câu thuộc các miền khác hơn, ví dụ *gợi ý phim*: train 3,0%, dev 6,4%, test 7,5%.
- **Test "khó" hơn về cấu trúc:** trung bình 2,19 slot/câu so với 1,49 ở train, và câu dài hơn (p95 = 24 so với 19 âm tiết).
- **Hệ quả [ĐX]:** độ khó của test VN-SLU đến từ **ít nhất 3 nguồn**: value shift, label shift, và câu nhiều slot hơn. Báo cáo cần tách riêng từng nguồn, ví dụ báo kết quả theo miền và theo số slot/câu. Đây là phân tích đúng tinh thần Chương 4 (distribution shift).
- **Intent gần chạm trần:** riêng TF-IDF đã đạt 95,9. Phần đáng nghiên cứu nằm ở **slot và Utt Acc** (hiện 62,1).

## 5. Tài nguyên tính toán [KC]
- XLM-R-base có 278M tham số. Câu sau khi tách subword có độ dài trung vị 14 và p95 là 21.
- Trên CPU (14 thread) mất **khoảng 17,8 phút/epoch**, nên một lượt chạy khoảng 5 epoch mất khoảng 1,5 giờ.
- Kế hoạch có khoảng 30 lượt chạy Transformer, tức **khoảng 45 giờ CPU**, quá sát với lịch 2 tuần.
- → **Nên dùng Kaggle GPU cho XLM-R/PhoBERT** [ĐX]. Mô hình BiLSTM và CRF vẫn chạy trên máy nhà.

## 6. Đề xuất cập nhật kế hoạch [ĐX]
1. **Trục lõi:** A (value shift) và B (mất dấu). Trục C vẫn là tùy chọn.
2. Phần phân tích ở GĐ3 thêm: kết quả theo miền intent, và theo số slot/câu.
3. GĐ2 chạy các mô hình Transformer trên Kaggle. Cần bạn tạo tài khoản Kaggle và bật GPU.
