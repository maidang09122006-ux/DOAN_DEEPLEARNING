# GĐ4: kết quả cải tiến có mục tiêu và ablation (11/12/2026)

- Đặc tả đã duyệt: `docs/gd4_spec.md`. Mọi siêu tham số chọn trên **dev**; **test chấm đúng một lần** bằng `scripts/score_gd4_test.py` sau khi khóa cấu hình.
- 3 seed (42/43/44) cho mọi cấu hình cuối. Grid chọn siêu tham số chỉ chạy trên B2, seed 42.
- Bảng đầy đủ: `docs/gd4_dev_table.md`, `docs/gd4_test_table.md`, `docs/gd4_bootstrap_table.md` (dev), `docs/gd4_bootstrap_test_table.md` (test).
- Tạo lại: `scripts/summarize_gd4.py`, `scripts/bootstrap_gd4.py [test]`, `scripts/score_gd4_test.py`.
- Nhãn: **[KC]** đã kiểm chứng từ file kết quả · **[ĐX]** suy đoán.

## 0. Kết luận theo tiêu chí đặt trước (gd4_spec §6) [KC]

| Tiêu chí | Ngưỡng | Kết quả dev (3 seed) | Đạt |
|---|---|---|---|
| B: Slot F1 ở trộn 30% (B2 + nhiễu so với B2) | ≥ +10 | **+24,41** [+22,96; +25,82] | Đạt |
| B: câu sạch không giảm quá 1 điểm | cận dưới KTC > −1 | +0,33 [−0,16; +0,83] | Đạt |
| B: Telex khi huấn luyện **không** có Telex | > 0 | 76,4 so với 58,6 (**chỉ seed 42**, chưa bootstrap) | Đạt, bằng chứng yếu |
| A: recall giá trị lạ chuẩn hóa độ dài (B2 + thay giá trị so với B2) | ≥ +3 | **+4,75** [+3,62; +5,90] | Đạt |
| A: câu sạch không giảm quá 1 điểm | cận dưới KTC > −1 | +0,42 [−0,11; +0,95] | Đạt |

Cả chín so sánh chính đều bác bỏ H0 trên dev sau hiệu chỉnh Holm (bảng §4). Cả hai tiêu chí **được xác nhận lại trên test** (§3).

## 1. Cấu hình cuối (đã chọn trên dev, seed 42)
- **B (nhiễu):** `q = 0,5`, loại nhiễu {bỏ dấu, Telex, viết tắt}, mức {0,1; 0,3; 0,5}. Chọn theo `select_mixed_0.3` (cao nhất 87,7; ba giá trị q chênh nhau chỉ 0,1–0,4, nằm trong nhiễu của 1 seed [ĐX]).
- **A (thay giá trị):** `p = 0,5`, kho giá trị theo (loại slot, intent) lấy từ train. Chọn theo recall giá trị lạ chuẩn hóa độ dài (79,1, so với 77,1 ở p = 0,2). p = 0,5 là biên trên của grid nên chưa biết p cao hơn có tốt hơn không.
- **Che giá trị (A-mask) bị loại:** p = 0,1 cho −0,3 và p = 0,3 cho −3,4 điểm (kết quả âm, xem §5).
- B3 và BiLSTM dùng đúng q = 0,5 của B2 (không grid lại).

## 2. Dev, 3 seed, Slot F1 (mean ± std)
Trong ngoặc: sau khi "sửa câu trước" (restore-then-parse), nếu có.

| Cấu hình | Sạch | Trộn 30% | Bỏ dấu 100% | Telex 30% | ViLexNorm 1x | ViLexNorm 3x | Recall giá trị lạ (chuẩn hóa độ dài) |
|---|---|---|---|---|---|---|---|
| B2 gốc | 88,8 ± 0,2 | 62,4 ± 0,9 (88,0) | 13,6 ± 1,7 | 58,7 ± 1,5 | 85,9 (86,1) | 83,2 (84,1) | 74,5 ± 1,1 |
| B2 + B | 89,1 ± 0,5 | 86,8 ± 1,1 | 78,8 ± 3,1 | 87,0 ± 0,8 | 88,1 | 87,2 | 74,4 ± 0,6 |
| B2 + A | 89,2 ± 0,1 | 62,5 ± 2,2 | 11,8 ± 0,7 | 58,9 ± 2,1 | 86,4 | 83,3 | **79,2 ± 1,6** |
| **B2 + A + B** | **89,5 ± 0,1** | **88,4 ± 0,9** | **82,9 ± 2,1** | **88,1 ± 0,8** | **88,6** | **87,4** | **80,6 ± 1,2** |
| B3 gốc | 87,4 ± 0,1 | 63,6 ± 2,0 (87,2) | 12,4 ± 2,1 | 61,0 ± 2,5 | 84,3 (85,0) | 80,5 (82,5) | 73,4 ± 0,4 |
| B3 + B | 88,1 ± 0,2 | 84,2 ± 0,3 | 66,8 ± 0,7 | 86,0 ± 0,2 | 86,8 | 85,4 | 72,3 ± 0,8 |
| B1wd gốc | 86,7 ± 0,0 | 76,9 ± 0,5 (86,2) | 25,0 ± 0,7 | 77,3 ± 0,2 | 84,8 (85,4) | 82,4 (84,3) | 63,0 ± 0,5 |
| B1wd + B | 87,6 ± 0,3 | 81,6 ± 0,1 | 55,9 ± 1,3 | 80,4 ± 0,5 | 86,2 | 85,1 | 64,6 ± 0,5 |

## 3. Test, chấm một lần, 3 seed, Slot F1 (mean ± std) [KC]

| Cấu hình | Intent | Sạch | Utt Acc | Trộn 30% | Bỏ dấu 100% | Telex 30% | Viết tắt 30% | ViLexNorm 1x | ViLexNorm 3x | Recall giá trị lạ (chuẩn hóa độ dài) |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 gốc | 96,0 ± 0,3 | 81,8 ± 0,4 | 64,6 | 59,4 ± 1,5 | 14,7 ± 0,5 | 54,6 ± 0,9 | 80,6 | 79,3 ± 0,6 | 76,5 ± 1,3 | 70,2 ± 1,0 |
| B2 gốc + sửa trước | 96,0 ± 0,4 | 81,5 ± 0,3 | 64,1 | **81,0 ± 0,4** | **79,4 ± 0,3** | 81,3 ± 0,3 | 81,4 | 80,1 ± 0,4 | 78,0 ± 0,5 | n/a |
| B2 + B | 96,3 ± 0,2 | 82,0 ± 0,3 | 64,7 | 80,3 ± 0,9 | 71,8 ± 2,5 | 80,3 ± 1,1 | 82,1 | 81,6 ± 0,3 | 80,5 ± 0,3 | 70,4 ± 0,7 |
| B2 + A | 95,9 ± 0,1 | 83,0 ± 0,4 | 65,3 | 59,9 ± 0,8 | 13,0 ± 1,5 | 55,6 ± 1,0 | 81,3 | 80,3 ± 0,5 | 77,1 ± 1,5 | 75,8 ± 1,3 |
| **B2 + A + B** | 96,2 ± 0,2 | **83,3 ± 0,1** | **66,4** | 81,8 ± 0,2 | 75,3 ± 1,5 | **81,7 ± 0,5** | **83,2** | **82,7 ± 0,1** | **81,3 ± 0,3** | **77,3 ± 0,9** |
| B3 gốc | 96,0 ± 0,4 | 81,2 ± 0,3 | 63,0 | 59,4 ± 1,1 | 13,7 ± 1,3 | 56,1 ± 2,5 | 79,3 | 78,3 ± 0,3 | 74,2 ± 0,4 | 70,5 ± 0,6 |
| B3 gốc + sửa trước | 96,1 ± 0,4 | 81,0 ± 0,3 | 62,7 | 80,6 ± 0,3 | 79,1 ± 0,3 | 80,8 ± 0,2 | 80,9 | 79,3 ± 0,4 | 76,5 ± 0,6 | n/a |
| B3 + B | 96,5 ± 0,2 | 82,1 ± 0,4 | 64,1 | 77,9 ± 0,2 | 60,9 ± 0,5 | 79,5 ± 0,3 | 81,5 | 80,8 ± 0,4 | 79,0 ± 0,5 | 69,7 ± 1,3 |
| B1wd gốc | 94,8 ± 0,2 | 79,6 ± 0,3 | 60,1 | 70,3 ± 0,7 | 25,1 ± 0,7 | 69,8 ± 0,3 | 78,3 | 77,5 ± 0,6 | 75,0 ± 0,5 | 59,3 ± 0,4 |
| B1wd gốc + sửa trước | 94,8 ± 0,1 | 79,4 ± 0,3 | 59,8 | 79,2 ± 0,3 | 78,0 ± 0,3 | 79,4 ± 0,3 | 79,4 | 78,4 ± 0,3 | 77,2 ± 0,4 | n/a |
| B1wd + B | 95,5 ± 0,3 | 80,1 ± 0,4 | 61,5 | 74,3 ± 0,5 | 51,1 ± 0,8 | 72,7 ± 0,1 | 79,7 | 79,1 ± 0,3 | 77,3 ± 0,3 | 61,1 ± 0,5 |

Bootstrap trên test (`docs/gd4_bootstrap_test_table.md`): 8 trong 9 so sánh chính bác bỏ H0 sau Holm; **một so sánh không** (xem §4).

## 4. Bootstrap có hiệu chỉnh Holm (dev và test) [KC]
Paired bootstrap theo câu, 10.000 lần; metric tính cho từng seed rồi lấy trung bình qua seed. Hiệu = A − B, đơn vị điểm phần trăm, KTC 95% percentile. Họ so sánh chính gồm 9 dòng; Holm với α = 0,05 (một phía).

| So sánh | Dev: hiệu [KTC] | Test: hiệu [KTC] | Holm (dev / test) |
|---|---|---|---|
| B2+B > B2, trộn 30% | +24,41 [+22,96; +25,82] | +20,94 [+19,88; +22,00] | bác bỏ / bác bỏ |
| B2+B > B2, ViLexNorm 3x | +3,99 [+3,26; +4,75] | +3,99 [+3,41; +4,58] | bác bỏ / bác bỏ |
| B2+B > B2 **sửa trước**, ViLexNorm 3x | +3,11 [+2,38; +3,84] | +2,53 [+1,98; +3,08] | bác bỏ / bác bỏ |
| B2+A > B2, giá trị lạ (chuẩn hóa độ dài) | +4,75 [+3,62; +5,90] | +5,57 [+4,74; +6,40] | bác bỏ / bác bỏ |
| A+B > B, giá trị lạ (đóng góp của A) | +6,18 [+4,97; +7,41] | +6,94 [+6,11; +7,77] | bác bỏ / bác bỏ |
| A+B > A, trộn 30% (đóng góp của B) | +25,85 [+24,31; +27,32] | +21,94 [+20,88; +23,00] | bác bỏ / bác bỏ |
| B3+B > B3, trộn 30% | +20,60 [+19,14; +22,06] | +18,48 [+17,45; +19,51] | bác bỏ / bác bỏ |
| B1wd+B > B1wd, trộn 30% | +4,68 [+3,82; +5,54] | +4,00 [+3,36; +4,65] | bác bỏ / bác bỏ |
| B1wd+B > B1wd **sửa trước**, ViLexNorm 3x | +0,83 [+0,17; +1,48] | **+0,11 [−0,46; +0,69]** | bác bỏ (biên) / **không bác bỏ** |

Câu sạch (cận dưới KTC 95% > −1 điểm là đạt): cả 5 kiểm tra đạt ở cả dev và test. Trên test, B2+A tăng câu sạch **+1,13 [+0,61; +1,64]** và B2+A+B tăng **+1,50 [+0,97; +2,03]**, tức là thay giá trị còn giúp cả dữ liệu sạch.

Lưu ý: bootstrap chỉ lấy mẫu lại câu, không phản ánh dao động giữa seed (n = 3). Bootstrap trên test chỉ phân tích lại dự đoán đã chấm, không dùng để chọn gì.

## 5. Diễn giải [KC cho số liệu; ĐX cho cách giải thích]

1. **Hai kỹ thuật bổ trợ và gần như độc lập.** Nhiễu không giúp giá trị lạ (test 70,4 so với 70,2) và thay giá trị không giúp nhiễu (test trộn 30%: 59,9 so với 59,4). Ghép lại cho được cả hai (giá trị lạ 77,3; trộn 30% 81,8). Không thấy triệt tiêu lẫn nhau (câu hỏi phụ ở spec §4).
2. **Mạch B có tác dụng thật nhưng không "thắng tuyệt đối" cách sửa câu trước.**
   - Trên nhiễu **tự sinh**, bước sửa câu đạt ngang hoặc hơn mô hình huấn luyện chống nhiễu (test, B2, trộn 30%: 81,0 so với 80,3; bỏ dấu 100%: 79,4 so với 71,8). Đúng như đã cảnh báo ở spec §2.3: bộ sửa đảo đúng quy tắc của bộ sinh nhiễu, nên đây là **cận trên**.
   - Trên nhiễu **theo mẫu người thật** (ViLexNorm), mô hình huấn luyện chống nhiễu **hơn** sửa câu trước ở cả B2 và B3: B2 +2,5 (3x, có ý nghĩa theo bootstrap) và B3 +2,5 (3x, chưa chạy bootstrap). Ghép cả hai cách không giúp: ở seed 42, B2 + B có sửa trước còn kém hơn nhẹ so với không sửa (87,4 so với 87,8 ở ViLexNorm 3x; mới 1 seed).
   - Với **BiLSTM**, trên test hai cách **hòa** (+0,11, KTC chứa 0). Trên dev nhìn có vẻ nhỉnh (+0,83) nhưng không lặp lại ở test, nên **không có bằng chứng** là huấn luyện chống nhiễu hơn sửa câu trước ở BiLSTM.
3. **Mức tăng nhỏ hơn trên test so với dev**, nhất quán với việc test khó hơn: B2 + B ở trộn 30% tăng +24,4 (dev) so với +20,9 (test).
4. **Hiệu quả của B phụ thuộc cách tách từ** [ĐX, chưa kiểm chứng riêng]: B2 tăng nhiều (+21 trên test, trộn 30%), B3 ít hơn (+18), BiLSTM ít nhất (+4). Giả thuyết: từ điển đóng của BiLSTM biến dạng nhiễu thành `<unk>`; subword của XLM-R vẫn nhìn thấy chữ bên trong. B3 dùng tách từ ngoài (underthesea) nên ở giữa.
5. **Tổng quát sang loại nhiễu chưa thấy chỉ một phần:** khi huấn luyện không có Telex, mô hình vẫn khá hơn gốc trên Telex (dev, seed 42: 76,4 so với 58,6) nhưng thua nhiều so với bản có Telex (87,9). Chỉ có 1 seed nên chỉ dùng để hỗ trợ, không dùng như kết luận.
6. **Mạch A: thay giá trị có tác dụng, che giá trị không.**
   - Thay giá trị (p = 0,5): recall giá trị lạ +5,6 (test, chuẩn hóa độ dài), và còn tăng Slot F1 sạch +1,1.
   - Khoảng chênh seen−unseen thu hẹp một phần chứ không xóa: giá trị lạ vẫn khó hơn giá trị đã gặp.
   - Thay giá trị tăng **cả** recall giá trị đã gặp, nên một phần lợi ích là gán nhãn tốt hơn nói chung, không riêng cho giá trị lạ.
   - Che giá trị là **kết quả âm**: mô hình học nhận ra token mask rất tốt (recall phép thử mask 35 → 87) nhưng không chuyển sang giá trị thật chưa gặp.
   - Nhiễu (B) **không** giúp giá trị lạ ở B2 và B3, và B3 + B có xu hướng giảm nhẹ (dev 72,3 so với 73,4; test 69,7 so với 70,5; chưa kiểm định).
7. **Mô hình tốt nhất sau GĐ4:** B2 + A + B. Test: Slot F1 sạch 83,3 ± 0,1 (so với 81,8 của B2 gốc), ViLexNorm 3x 81,3 (so với 76,5), giá trị lạ 77,3 (so với 70,2).

## 6. Hạn chế (phải ghi trong báo cáo cuối)
- Grid chỉ trên 1 seed; q và p chọn theo chênh lệch nhỏ (q: 0,1–0,4 điểm). p = 0,5 là biên trên của grid.
- Thí nghiệm "nhiễu chưa thấy" (không Telex) chỉ có 1 seed.
- Nhiễu huấn luyện và nhiễu tự sinh khi đánh giá **dùng chung bộ sinh và bảng viết tắt** của nhóm. Nhiễu ViLexNorm độc lập hơn nhưng là bình luận mạng xã hội áp lên câu lệnh, không phải nhiễu thật của chính câu lệnh. Nhóm đã quyết định không làm tập gõ tay và không để LLM tự sinh nhiễu.
- Ánh xạ nhiễu ViLexNorm rút từ **dev + test của ViLexNorm** và chỉ dùng để đánh giá; ViLexNorm train chưa dùng.
- Đối thủ "sửa câu trước" do nhóm tự cài (bigram + Viterbi), có thể kém xa các hệ thống chuẩn hóa chuyên dụng; phần Telex và viết tắt là cận trên.
- B3 + B và B1wd + B dùng q của B2 chứ không tự chọn.
- Bootstrap chỉ lấy mẫu lại câu, không phản ánh dao động giữa seed; chỉ có 3 seed.
- Test chấm một lần: nếu cần chỉnh cấu hình nào nữa thì phải ghi là sau khi đã nhìn test.
