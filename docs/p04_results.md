# P0-4: kết quả lịch LR ngân sách cố định và LR riêng cho CRF

> Ghi 15/12/2026. Mục 1–7 chỉ dev. Mục 8: chấm test một lần cho R4 (preregistration mục 2).
> Thiết kế: `docs/spec_p04_lr_schedule.md`. Luật đặt trước: `docs/gd5_preregistration.md` §1.3–1.4, sửa đổi §1.10, nhật ký §1.9 và §1.11.
> Bảng đầy đủ do script sinh: `docs/p04_tables.md`, `docs/p04_results.json` (`scripts/p04_analysis.py`). Hình: `docs/fig/p04/`.
> Nhãn: [KC] kiểm chứng từ file · [ĐX] diễn giải, chưa có thí nghiệm tách riêng.

## 1. Tóm tắt

- **Giai đoạn 1** (R1, R2, R3: lịch ngắn có warmup và weight decay, R2 thêm LLRD): **không recipe nào đạt**. Cả ba thua R0 trên dev nhiễu `select_mixed_0.3`, với KTC 95% nằm hẳn dưới 0. **S\* = R0.** [KC]
- **Giai đoạn 2** (R4 = R0 + LR 1e-3 riêng cho CRF): **R4 đạt cả bốn điều kiện**, nên **F = R4**. [KC]
- R4 **không tốt hơn** R0 về chất lượng: Slot F1 +0,19 điểm, KTC cắt qua 0. Cái R4 sửa được là **CRF thật sự học ràng buộc IOB2**: nhãn I- sai luật giảm từ 96 xuống 5 (cộng 3 seed). [KC]
- Điều kiện (b) của R4 đạt **sát ngưỡng**: cận dưới −0,96 điểm so với ngưỡng −1,00. [KC]

## 2. Giai đoạn 1: R1–R3 so với R0 (3 seed)

| Recipe | Intent | Slot F1 sạch | `select_mixed_0.3` | Δ so với R0 (KTC 95%) | Bước | Phút train | Đạt? |
|---|---|---|---|---|---|---|---|
| R0 | 96,54 | 89,48 | 87,93 | – | 14.314 | 68,3 | mốc |
| R1 | 96,40 | 89,18 | 86,51 | −1,42 [−2,03; −0,80] | 4.210 | 20,2 | không: (a), (b) |
| R2 | 96,40 | 89,13 | 86,08 | −1,85 [−2,61; −1,09] | 4.210 | 20,1 | không: (a), (b) |
| R3 | 96,28 | 89,68 | 87,31 | −0,61 [−1,15; −0,07] | 6.315 | 29,6 | không: (b) |

Đọc kết quả:
- Trên dev sạch, lịch ngắn không thua: R3 còn cao hơn R0 về Slot F1 (+0,21, KTC [−0,25; 0,68]). [KC]
- Trên dev nhiễu, cả ba thua rõ. [KC] Giả thuyết: augmentation B sinh nhiễu mới mỗi epoch, nên độ bền với nhiễu cần nhiều bước hơn độ chính xác trên dev sạch. R1/R2 (10 epoch) thua nhiều hơn R3 (15 epoch), cùng chiều giả thuyết. [ĐX]
- LLRD (R2) không giúp: ngang R1 trên dev sạch, kém hơn trên dev nhiễu. [KC]
- R1 khác R0 ở bốn điểm cùng lúc (số epoch, warmup, weight decay, điểm cuối lịch). Đây là so sánh recipe, không tách được từng yếu tố.
- CRF ở R1–R3 gần như không học: ΣLR CRF tới checkpoint 0,08–0,12; max|T| 0,15–0,17; B→I +0,03 (D1 đúng). [KC]

## 3. Giai đoạn 2: R4 so với R0 (3 seed)

| | R0 (B2 + A + B) | R4 | Δ (R4 − R0) |
|---|---|---|---|
| Intent Acc | 96,54 | 96,35 | −0,19 |
| Slot F1 dev sạch | 89,48 | 89,67 | +0,19 (KTC [−0,27; 0,69]) |
| Slot F1 theo seed 42 / 43 / 44 | 89,43 / 89,63 / 89,38 | 89,63 / 89,43 / 89,94 | +0,20 / −0,20 / +0,56 |
| `select_mixed_0.3` | 87,93 | 87,53 | −0,40 (KTC [−0,96; 0,15]) |
| `mixed_0.3` | 88,39 | 87,90 | −0,49 (KTC [−1,05; 0,08]) |
| `vilex_1x` / `vilex_3x` | 88,65 / 87,41 | 88,64 / 87,24 | −0,01 / −0,17 |
| CRF tại checkpoint: B→I / sai luật / start→I | +0,05 / −0,06 / −0,05 | **+0,74 / −1,19 / −0,78** | |
| CRF max\|T\| | 0,24 | 2,75 | |
| Nhãn I- sai luật trong dự đoán dev (3 seed) | 96 / 10.801 | **5 / 10.823** | −95% |
| ΣLR CRF tới checkpoint | 0,30 | 4,87 | |
| Best epoch | 22 / 32 / 18 | 8 / 13 / 20 | |
| Bước đã chạy / phút train (TB) | 14.314 / 68,3 | 9.964 / 45,9 | |

Nguồn: `p04_tables.md` §1–§4 [KC]. Thống kê CRF của R0 lấy từ `training_dynamics.md` T2, vì run R0 (GĐ4) chưa có log CRF theo epoch. [KC]

**Áp luật §1.4** (so với S\* = R0): (a) Δ slot +0,19 ≥ −0,3: đạt. (b) cận dưới −0,96 > −1,00: đạt. (c) Δ intent −0,19 ≥ −0,5: đạt. (d) B→I +0,74 ≥ +0,5 và sai luật −1,19 ≤ −0,5: đạt. Từng seed đều qua (d): seed 42 là +0,61 / −0,90, thấp nhất trong 3 seed. [KC]

Đọc kết quả:
- **CRF học ngay từ epoch 1** và tăng đều suốt quá trình (Hình h3), giống CRF của B1. Chẩn đoán "LR quá nhỏ cho CRF" ở `training_dynamics.md` được xác nhận trên đủ 3 seed và trọn run. [KC]
- **Chất lượng không đổi đáng kể.** Emission của encoder đã gần như quyết định nhãn, nên CRF chỉ sửa các lỗi cấu trúc hiếm (khoảng 1% nhãn I-). Đúng dự đoán D5. [KC cho số; ĐX cho cách giải thích]
- **Hội tụ sớm hơn**: best epoch 8–20 so với 18–32. [KC] Chưa rõ vì sao; có thể CRF học được ràng buộc làm giảm loss slot nhanh hơn ở các epoch đầu. [ĐX]
- **Trên dev nhiễu, R4 hơi thấp hơn R0** (−0,4 đến −0,5), KTC cắt qua 0. Không kết luận được R4 kém hơn, nhưng cũng không được nói R4 bền hơn. [KC]

## 4. Dự đoán đặt trước (spec §4)

| | Nội dung | Kết quả |
|---|---|---|
| D1 | CRF ở R1–R3 (LR chung) còn "đứng yên" hơn R0: max\|T\| tại checkpoint ≤ 0,1 + ΣLR ≈ 0,2 | Đúng (0,15 / 0,16 / 0,17) |
| D2 | R4: B→I ≥ +0,5 và sai luật ≤ −0,5 | Đúng (+0,74 / −1,19) |
| D3 | R4 có ít nhãn I- sai luật hơn R0 | Đúng (5 so với 96) |
| D4 | R1 hoặc R2 đạt ngang R0 với khoảng 1/3 số bước | **Sai** (cả hai không đạt; S\* = R0) |
| D5 | Tác dụng của R4 lên Slot F1 sạch nhỏ, \|Δ\| < 0,3 điểm | Đúng (+0,21, KTC [−0,27; 0,69] theo bootstrap ghép câu; chênh trung bình 3 seed là +0,19) |

## 5. Quan sát tối ưu từ log R4 (chỉ mô tả, không dùng để chọn)

- **Clipping** vẫn chạy ở hầu hết các bước: tỉ lệ bước bị clip trong từng epoch không dưới 0,78 (thấp nhất ở các epoch cuối của seed 44); grad-norm TB epoch 1 là 30–34, epoch cuối 7–10. Thấp hơn R1–R3 (42–62 và 12–22). [KC, `train_log.csv`]
- **Grad-norm theo lớp** (trung vị trên toàn run, 3 seed): lớp 1–3 lớn nhất (3,6–4,6), giảm dần lên trên, lớp 11 còn 1,0–1,2. Gradient không tiêu biến ở các lớp dưới. Hình h4 (seed 42). [KC]
- **Grad-norm của CRF** rất nhỏ (trung vị 0,05–0,06), so với head 1,0–1,3. Với Adam, cỡ bước không phụ thuộc cỡ gradient, nên CRF vẫn học được khi LR đủ lớn. [KC cho số; ĐX cho diễn giải]

## 6. Hình

| File | Nội dung | Dùng ở |
|---|---|---|
| `h1_lr_schedule` | LR theo bước của R0–R4 | Chương 3 §3.8 |
| `h2_select` | `select` dev theo epoch | Chương 3 §3.8 |
| `h3_crf` | max\|T\|, B→I, sai luật theo epoch: R1–R3 so với R4 | Chương 3 §3.7.4 |
| `h4_layer_gradnorm` | Heatmap grad-norm theo lớp × bước, R4 seed 42 | Chương 3 §3.6 |
| `h5_update_ratio` | ‖Δθ‖/‖θ‖ theo nhóm tham số | Chương 3 §3.6 |

## 7. Giới hạn

- 3 seed mỗi recipe; KTC bootstrap ghép theo câu (B = 10.000), không tính phương sai giữa seed riêng.
- R4 chỉ đổi LR của CRF. Không thử LR riêng cho head (R5 bị bỏ theo luật §1.4 khi S\* = R0).
- R0-log và E-clip không chạy (§1.10). Hình tối ưu vẽ từ R1–R4.
- Test chỉ chấm một lần (mục 8); kết quả không dùng để chọn lại.

## 8. Chấm test một lần (P0-7)

> Theo preregistration mục 2 (ghi trước khi dự đoán test). Bảng do script sinh: `docs/p07_test_table.md`, `docs/p07_test.json`. Phần này dành cho chương 4.

| Test, 3 seed | R0 (B2 + A + B) | R4 (LR CRF 1e-3) | Δ bootstrap R4 − R0 (KTC 95%) |
|---|---|---|---|
| Intent Acc | 96,15 ± 0,21 | 96,21 ± 0,17 | |
| Slot F1 sạch | 83,33 ± 0,11 | 83,46 ± 0,29 | +0,13 [−0,29; 0,54] |
| Utt Acc | 66,39 ± 0,15 | 66,17 ± 0,36 | |
| Slot F1 `mixed_0.3` | 81,83 ± 0,17 | 81,49 ± 0,88 | −0,33 [−0,81; 0,15] |
| Slot F1 `nodiac_1.0` | 75,33 ± 1,48 | 73,06 ± 2,69 | |
| Slot F1 `telex_0.3` / `abbrev_0.3` | 81,69 / 83,23 | 81,20 / 83,32 | |
| Slot F1 `vilex_1x` / `vilex_3x` | 82,73 / 81,33 | 82,68 / 81,28 | −0,05 [−0,47; 0,37] (vilex_1x) |
| Recall `swap_unseen` (chuẩn hóa độ dài) | 77,32 ± 0,91 | 76,55 ± 1,74 | |
| Nhãn I- sai luật trên `orig` (3 seed) | 299 / 19.810 | **46 / 19.943** | −85% |

Đọc theo luật §2.4 (đặt trước):
- Trên cả ba tập có bootstrap, KTC đều chứa 0: R4 và R0 **không phân biệt được** về Slot F1. [KC]
- CRF đã học làm nhãn I- sai cấu trúc trên test giảm 85%, cùng chiều với dev (−95%). [KC]
- Kết quả test khớp hai dự đoán đặt trước. Recipe cuối vẫn là R4, đúng như đã chọn trên dev.
- `nodiac_1.0` của R4 thấp hơn 2,3 điểm nhưng độ lệch chuẩn giữa seed lớn (2,69) và không có bootstrap cho tập này; không kết luận. [KC cho số]
