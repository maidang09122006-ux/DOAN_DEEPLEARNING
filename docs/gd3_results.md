# GĐ3: kết quả chẩn đoán (09/12/2026)

- Dev: 22 run (B0; B1, B1+char, mỗi loại có thêm bản word dropout; B1 đối chứng patience 10; B2; B3), mean ± std qua 3 seed. B0 chỉ có 1 run.
- **Test đã được chấm đúng một lần** (§1), từ dự đoán lưu sẵn, theo Q1 đã duyệt.
- Bảng đầy đủ: `docs/gd3_suite_tables.md` (dev, mọi tập nhiễu), `docs/gd3_test_table.md`, `docs/gd3_bootstrap_table.md`.
- Tạo lại: `scripts/make_eval_sets.py` → `scripts/eval_suite.py` (qua `scripts/run_gd3_suites.sh`) → `scripts/summarize_suite.py`, `scripts/diag_groups.py`, `scripts/bootstrap.py`.

## 0. Kết luận cho Gate G3 (theo ngưỡng đặt trước ở spec §8)
Mô hình tốt nhất trên dev là B2 (XLM-R).

| Điều kiện | Ngưỡng | B2 đo được | Kết quả |
|---|---|---|---|
| 1. Học thuộc giá trị: Slot F1 swap-seen − swap-unseen | ≥ 5 điểm, KTC không chứa 0 | 87,7 − 80,0 = **7,7** (recall span: 9,4; KTC [7,9; 11,0]) | **Thỏa** |
| 2. Yếu với nhiễu: Slot F1 tụt ở mixed 30% | ≥ 10 điểm | 88,8 → 62,4 = **−26,4** | **Thỏa** |

→ Cả hai điểm yếu đều có bằng chứng, nên GĐ4 làm **cả hai hướng** (có ablation riêng): (A) chống học thuộc giá trị, (B) huấn luyện chống nhiễu. Chi tiết đề xuất ở §6.

## 1. Test, chia nhóm seen / partial / new (chấm một lần)
Test có 2.401 câu: 3.821 slot seen, 1.142 partial, 289 new. 3 seed, B0 1 run. Mean ± std.

| Cấu hình | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | Gap |
|---|---|---|---|---|---|---|---|
| B0 | 95,25 | 72,05 | 50,60 | 79,90 | 36,95 | 21,11 | 27,76 |
| B1 | 94,07 ± 0,27 | 78,86 ± 0,05 | 58,93 ± 0,51 | 86,03 | 55,20 | 40,72 | 20,67 |
| B1 + word dropout | 94,84 ± 0,15 | 79,57 ± 0,33 | 60,09 ± 0,23 | 87,27 | 55,28 | 32,06 | 21,50 |
| B1+char + word dropout | 95,04 ± 0,44 | 79,71 ± 0,53 | 60,34 ± 0,53 | 86,77 | 56,28 | 41,18 | 20,55 |
| **B2 XLM-R** | 96,04 ± 0,33 | **81,83 ± 0,39** | **64,58 ± 0,72** | **88,84** | 62,61 | 55,71 | 17,79 |
| **B3 PhoBERT** | 96,03 ± 0,36 | 81,21 ± 0,26 | 63,03 ± 0,40 | 86,68 | 62,38 | **58,48** | **16,75** |

(B1 patience 10 và B1+char gốc nằm trong `docs/gd3_test_table.md`.)

**Nhận xét [KC trên số liệu; diễn giải là ĐX]**
1. **Test khó hơn dev rõ rệt, với mọi mô hình:** Slot F1 của B2 là 88,8 (dev) → 81,8 (test), của B1 là 85,7 → 78,9. Thứ tự giữa các mô hình giữ nguyên.
2. **Khoảng tụt do giá trị lạ lớn hơn ở test:** gap của B2 là 14,6 (dev) → 17,8 (test). Test có tỉ lệ slot unseen cao hơn (khoảng 27% so với khoảng 20% ở dev).
3. **Phần khó nhất nằm ở miền trợ lý ảo:** Slot F1 miền nhà thông minh gần như đã giải xong (97,1–98,6), còn miền trợ lý chỉ 73,7–77,4 (từ B1 trở lên; B0 chỉ 64,9). Cùng chiều với dev và với phát hiện label shift ở GĐ1.
4. **B2 và B3 gần nhau:** B2 hơn nhẹ ở Slot F1 (+0,6) và ở nhóm seen. B3 hơn ở nhóm new (+2,8) và gap nhỏ nhất. Các chênh lệch này đều nhỏ hơn 1–2 lần std, nên không kết luận mạnh về test.
5. Loại 7 câu bị gắn cờ `broken_annotation` chỉ đổi Slot F1 khoảng 0,05 điểm (ví dụ B2: 81,83 → 81,86). Không ảnh hưởng kết luận.

## 2. Value swap (trục A, RQ2): có thuộc lòng giá trị không?
Câu dev; 1.315 câu có ít nhất một slot được thay, 2.144 span. Kho giá trị unseen lấy từ dev. **Giá trị "unseen" ở đây là pha trộn: 90% partial (1.922) và 10% new (222)**, nên đây là phép thử với giá trị lạ nhưng thường chia sẻ âm tiết với giá trị đã gặp.

| Mô hình | Recall span, câu gốc | Swap-seen | Swap-unseen | Chênh (seen − unseen) |
|---|---|---|---|---|
| B0 | 75,0 | 78,1 | 56,0 | **22,1** |
| B1 | 83,8 ± 0,4 | 83,0 ± 0,4 | 69,2 ± 0,3 | 13,8 ± 0,7 |
| B1 + word dropout | 84,8 ± 0,1 | 84,3 ± 0,8 | 68,6 ± 0,6 | 15,7 ± 1,3 |
| B1+char + word dropout | 85,0 ± 0,1 | 84,1 ± 0,6 | 68,6 ± 1,0 | 15,5 ± 0,8 |
| B2 XLM-R | 88,1 ± 0,5 | 86,8 ± 1,6 | 77,4 ± 1,1 | 9,4 ± 1,1 |
| B3 PhoBERT | 85,8 ± 0,2 | 84,9 ± 0,4 | 76,7 ± 0,4 | **8,2 ± 0,3** |

- **Đối chứng sạch:** swap-seen chỉ thấp hơn câu gốc khoảng 1 điểm (ví dụ B1: 83,8 → 83,0), còn swap-unseen thấp hơn 14 điểm. Vậy việc đổi giá trị bản thân nó **không** gây tụt; cái gây tụt là giá trị **chưa gặp** [KC].
- Cả 7 mô hình đều có chênh lệch seen − unseen khác 0 một cách có ý nghĩa (bootstrap KTC 95% không chứa 0, ví dụ B2: [+7,9; +11,0]).
- Pretrained giảm chênh lệch từ khoảng 14–16 xuống 8–9 điểm, nhưng **không xóa được**. Mô hình mạnh nhất vẫn bỏ sót khoảng 1 trên 4 span có giá trị lạ (recall 77,4).
- **Kết luận cho RQ2 [KC trên dev, trong phạm vi phép thử này]:** mô hình có thuộc lòng giá trị, và mức độ giảm dần theo thứ tự B0 > BiLSTM > Transformer.
- Hạn chế: kho giá trị lạ lấy từ dev và không kiểm tra tính hợp lý ngữ nghĩa khi ghép vào ngữ cảnh khác (xem spec §3.1).

**[Rà soát 10/12] Hai kiểm tra thêm về độ tin cậy của phép thử swap**
1. **Độ dài giá trị không giải thích được chênh lệch.** Giá trị unseen trung bình dài hơn (3,29 âm tiết so với 2,84 ở swap-seen), nên có thể nghi chênh lệch là do span dài khó hơn. Chuẩn hóa theo phân bố độ dài của swap-seen thì chênh lệch còn **lớn hơn**: B2 9,4 → 12,3; B3 8,2 → 11,5; B1 (patience 10) 13,9 → 18,6. Chênh lệch tập trung ở giá trị **ngắn** (B2: 1 âm tiết 25,7; 2 âm tiết 15,3; 3 âm tiết 13,2; từ 4 âm tiết 3,3), vì giá trị dài thường là partial chia sẻ nhiều âm tiết với giá trị đã gặp. Kết luận Gate G3 điều kiện 1 **giữ nguyên, và còn chắc hơn** [KC].
2. **Intent Acc trên tập swap không hợp lệ, không được báo cáo như một kết quả.** Ngay cả swap-seen cũng làm Intent Acc giảm khoảng 5–6 điểm (B1: 94,3 → 88,1; B2: 96,3 → 91,0). Lỗi mới chủ yếu là "tăng độ sáng" ↔ "tăng mức độ / âm lượng / nhiệt độ": intent phụ thuộc vào thiết bị (đèn → độ sáng, quạt → mức độ, điều hòa → nhiệt độ), nên thay "đèn" bằng "quạt" làm **nhãn intent gold sai**. Recall slot vẫn dùng được vì cả hai điều kiện đều chịu cùng ảnh hưởng này, nhưng từ nay phép swap phải **ràng buộc theo intent** (chỉ thay bằng giá trị từng đi cùng intent đó). Bài học này áp dụng trực tiếp cho slot substitution ở GĐ4.

## 3. Value mask: chưa diễn giải được, không dùng cho Gate
Recall loại slot khi giá trị bị thay bằng token `<mask>`: B0 0,6; B1 khoảng 36–41; B2 18,6 ± 14,2; B3 14,1 ± 11,9. Std của Transformer rất lớn.
- Token `<mask>` chưa từng xuất hiện lúc fine-tune, nên mô hình có thể đang phản ứng với một đầu vào lạ chứ chưa chắc là "thiếu thông tin giá trị". Phép thử này **trộn hai thứ** (mất giá trị, và đầu vào bất thường), nên mình không rút kết luận "mô hình có dựa vào ngữ cảnh" từ nó.
- Cách sửa nếu cần: huấn luyện có che ngẫu nhiên (entity masking, ứng viên của GĐ4), rồi mới đánh giá bằng mask. Khi đó phép thử mới hợp lệ.

## 4. Nhiễu văn bản (trục B)
Slot F1 trên dev, mean ± std. "Bị đổi" là tỉ lệ token thực sự bị biến đổi (thấp hơn mức nhiễu danh nghĩa vì có âm tiết không áp dụng được).

| Mô hình | Gốc | Bỏ dấu 30% (bị đổi 22%) | Bỏ dấu 100% | Telex 30% | Viết tắt 30% (bị đổi 5%) | Trộn 30% | Trộn 50% |
|---|---|---|---|---|---|---|---|
| B0 | 80,1 | 66,4 | 22,6 | 62,2 | 77,8 | 62,9 | 51,6 |
| B1 | 85,7 | 61,7 | 7,7 | 60,0 | 81,6 | 61,4 | 46,1 |
| **B1 + word dropout** | 86,7 | **76,0** | **25,0** | **77,3** | 85,4 | **76,9** | **66,2** |
| B1+char | 86,4 | 62,8 | 6,6 | 60,7 | 82,8 | 62,3 | 45,2 |
| B1+char + word dropout | 87,1 | 71,5 | 24,3 | 68,2 | 84,3 | 71,0 | 56,8 |
| B2 XLM-R | **88,8** | 62,7 | 13,6 | 58,7 | **87,9** | 62,4 | 46,9 |
| B3 PhoBERT | 87,4 | 63,4 | 12,4 | 61,0 | 85,7 | 63,6 | 46,4 |

**Nhận xét [KC trên dev; diễn giải là ĐX]**
1. **Lỗi `<unk>` ở bản BiLSTM gốc (phát hiện ở rà soát 09/12) có ảnh hưởng rất lớn đến kết quả nhiễu.**
   - Word dropout chỉ thêm khoảng +0,4–1,0 điểm Slot F1 trên dữ liệu sạch (không có ý nghĩa thống kê: +0,43, KTC [−0,14; +1,00]).
   - Nhưng với nhiễu bỏ dấu 30%, word dropout thêm **+15,3 điểm** (KTC [+14,1; +16,5]).
   - Kết luận ở GĐ2 rằng "BiLSTM sụp nặng hơn CRF khi mất dấu" chủ yếu là **hậu quả của lỗi này**, không phải đặc tính của BiLSTM. Mình đã đánh dấu sửa ở `docs/gd2_results.md`.
2. **Một cách sửa rất rẻ đánh bại Transformer pretrained dưới nhiễu:** B1 + word dropout đạt 76,0 ở bỏ dấu 30% và 76,9 ở trộn 30%, trong khi B2 chỉ đạt 62,7 và 62,4. Ngược lại ở dữ liệu sạch B2 hơn khoảng 2 điểm. Vậy "mô hình lớn hơn" **không** giải quyết trục B, còn "dạy mô hình dùng ngữ cảnh khi gặp từ lạ" thì có.
   - **[Rà soát 10/12] Phải nói đúng phạm vi:** đây là so một mô hình **có** kỹ thuật làm bền (word dropout) với một mô hình **không có** (B2 gốc). Nó cho thấy cách huấn luyện quan trọng hơn kích thước mô hình, nhưng **chưa** cho thấy BiLSTM tốt hơn XLM-R về bản chất. Phép so công bằng là B2 có huấn luyện chống nhiễu, và đó chính là thí nghiệm chính của GĐ4.
3. **Char-CNN không giúp, và dưới nhiễu còn gây hại:** với word dropout, thêm char-CNN làm Slot F1 ở bỏ dấu 30% **thấp hơn 4,5 điểm** (71,5 so với 76,0; KTC [−5,5; −3,6]). Giải thích [ĐX, chưa kiểm chứng]: đặc trưng ký tự của chữ đã bỏ dấu chưa từng xuất hiện lúc huấn luyện nên cho tín hiệu nhiễu, còn bản không có char-CNN rơi về vector `<unk>` đã học và dựa vào ngữ cảnh.
4. **Loại nhiễu:** viết tắt nhẹ nhất (Transformer chỉ tụt 1–2 điểm ở 30%, nhưng ở đây chỉ 5% token thực sự bị đổi). Bỏ dấu và Telex nặng ngang nhau.
5. **Hạn chế quan trọng:** tham số nhiễu là [ĐX], bảng viết tắt do mình tự lập và chưa hiệu chỉnh bằng dữ liệu thật (ViLexNorm chưa tải). Các con số cho thấy **hướng** tụt, chưa phải mức tụt trong thực tế.

## 5. So sánh thống kê (paired bootstrap, 10.000 lần, theo câu dev)
Bootstrap chỉ lấy mẫu lại câu, **không** phản ánh dao động giữa các seed (chỉ 3 seed), nên cần đọc cùng với std ở các bảng trên.

| So sánh | Chỉ số | Hiệu | KTC 95% | Ý nghĩa |
|---|---|---|---|---|
| B1+char − B1 | Slot F1 | +0,68 | [+0,13; +1,23] | Có, nhưng biên nhỏ |
| B2 − B3 | Slot F1 | +1,37 | [+0,55; +2,21] | Có |
| B2 − B1+char | Slot F1 | +2,41 | [+1,65; +3,16] | Có |
| B3 − B2 | Intent Acc | +0,66 | [+0,21; +1,11] | Có |
| B1+wd − B1 (patience 10) | Slot F1, dữ liệu sạch | +0,43 | [−0,14; +1,00] | **Không** |
| B1+char+wd − B1+wd | Slot F1, dữ liệu sạch | +0,37 | [−0,19; +0,92] | **Không** |
| B1+wd − B1 (patience 10) | Slot F1, bỏ dấu 30% | +15,30 | [+14,07; +16,52] | Có |
| B1+char+wd − B1+wd | Slot F1, bỏ dấu 30% | −4,54 | [−5,52; −3,56] | Có (char-CNN gây hại) |
| swap-seen − swap-unseen (7 mô hình) | recall span | +8,2 đến +22,1 | đều không chứa 0 | Có |

Ghi chú: đổi patience 5 → 10 thêm khoảng +0,6 Slot F1 cho B1 (85,68 → 86,28 trên dev), nên bản B1 chính thức dùng patience 10 khi so với B2, B3.

## 6. Đề xuất cho GĐ4 (chờ bạn duyệt trước khi code)
> **[10/12] Đã thay bằng `docs/gd4_spec.md`.** Bản mới sửa 6 lỗ hổng của đề xuất dưới đây. Phần dưới chỉ giữ lại để đối chiếu.
Cả hai điểm yếu đã thỏa ngưỡng, và đề tài có hai mạch rõ ràng. Tất cả đều đánh giá trên dev, test chỉ chấm một lần ở cuối cho cấu hình cuối.

**Mạch B (nhiễu), ưu tiên cao nhất vì khoảng cách lớn nhất và đã có manh mối:**
- Huấn luyện B2 và B3 với **nhiễu ngẫu nhiên khi huấn luyện** (bỏ dấu, Telex, viết tắt; mỗi câu một mức nhiễu ngẫu nhiên, sinh mới mỗi epoch).
- So với: B1 + word dropout (đối thủ mạnh bất ngờ dưới nhiễu), B2/B3 gốc.
- Ablation: từng loại nhiễu riêng, tỉ lệ 0,1/0,3/0,5, và cho dòng dưới nhiễu có kèm hay không có trộn dữ liệu sạch.
- Mục tiêu đo: Slot F1 ở trộn 30% tăng bao nhiêu, và Slot F1 trên dữ liệu sạch giảm bao nhiêu (tiêu chí không đánh đổi quá 1 điểm).

**Mạch A (giá trị lạ):**
- **Slot substitution** khi huấn luyện: thay giá trị slot bằng giá trị cùng loại lấy **từ train**, với xác suất p. Không dùng giá trị dev/test để huấn luyện.
- Đánh giá bằng swap-unseen đã có, cộng recall nhóm new.
- Ablation: p = 0,1/0,3/0,5, thay bằng giá trị đã gặp hay giá trị tổng hợp.
- Hạn chế cần nói trước: giá trị unseen đánh giá lấy từ dev, còn kho huấn luyện chỉ từ train, nên cải thiện đo trên dev là gián tiếp (không rò rỉ).

**Kiểm tra bổ sung nên có:** entity masking khi huấn luyện, để phép thử mask ở §3 trở nên hợp lệ.

Phần không làm: trục C (disfluency) vẫn hoãn.

## 7. Hạn chế và việc cần ghi rõ trong báo cáo
- Tham số nhiễu [ĐX], chưa hiệu chỉnh (cần ViLexNorm).
- "Unseen" trong swap là 90% partial, 10% new.
- Value mask chưa diễn giải được (§3).
- B3: thống kê tách từ trong `suite.json` cộng dồn cả các tập nhiễu nên không diễn giải được, và trần 97,9 chỉ tính cho dev sạch.
- Bootstrap chỉ lấy mẫu câu, không lấy mẫu seed.
- Mô hình lưu ở fp16 nên Slot F1 khi nạp lại lệch tối đa 0,04 điểm so với lúc huấn luyện (2/22 run), không ảnh hưởng kết luận.
- Intent Acc trên các tập swap không hợp lệ (§2, rà soát 10/12).
- Dev đã dùng để chọn cấu hình, checkpoint, và để sinh kho giá trị lạ cho swap. Test vẫn chưa dùng cho bất kỳ quyết định phát triển nào.
