# Động học huấn luyện (P0-A) — sinh tự động

Sinh bởi `scripts/training_dynamics.py` ngày 12/12/2026 21:21. Spec: `docs/spec_p0a_training_dynamics.md`. Chỉ đọc log, config, checkpoint, dự đoán **dev**; không đọc file test. Số thô: `docs/training_dynamics.json`. Hình: `docs/fig/train/`.

Run bị loại (dữ liệu khác): repro_phoatis_xlmr_s42_1208-102801, repro_phoatis_xlmr_s43_1208-110544, repro_phoatis_xlmr_s44_1208-114257. Run 1 seed (grid) chỉ ghi trong JSON: b1_lr0.0005_h128, b1_lr0.0005_h256, b1_lr0.001_h128, b1_lr0.001_h256, g4_b2_mask_p0.1, g4_b2_mask_p0.3, g4_b2_noise_q0.3, g4_b2_noise_q0.5_notelex, g4_b2_noise_q0.7, g4_b2_sub_p0.2.

## T1. Hội tụ (dev, 3 seed: 42/43/44)

`select` = trung bình (Intent Acc, Slot F1) trên dev sạch. Loss/batch đo khi dropout bật, trên dữ liệu đã augment (nếu có); B1 dùng c = 0,5, B2/B3 c = 0,45 → chỉ so trong cùng họ. Ep 95%/99% = epoch đầu tiên đạt 95%/99% của `select` tốt nhất. Giây/epoch: CPU chạy 3 run song song (dao động mạnh); log Kaggle không ghi loại GPU.

| Họ | n seed | Epoch đã chạy | Best epoch | Dừng vì | Loss/batch ep1 → best | select ep1 / 5 / 10 / best | Ep 95% | Ep 99% | Giây/epoch (trung vị) |
|---|---|---|---|---|---|---|---|---|---|
| B1 (patience 5) | 3 | 27/31/24 | 22/26/19 | early/early/early | 5,00 → 0,08 | 59,9 / 87,3 / 89,5 / 90,3 | 4/4/4 | 11/13/10 | 81 (CPU) |
| B1 (patience 10) | 3 | 26/41/43 | 16/31/33 | early/early/early | 5,00 → 0,08 | 59,9 / 87,3 / 89,5 / 90,6 | 4/5/4 | 11/9/22 | 112 (CPU) |
| B1wd | 3 | 41/46/35 | 31/36/25 | early/early/early | 5,61 → 0,22 | 52,3 / 86,9 / 89,7 / 91,1 | 5/6/5 | 12/15/13 | 110 (CPU) |
| B1c | 3 | 27/30/23 | 22/25/18 | early/early/early | 5,07 → 0,08 | 55,2 / 87,6 / 89,5 / 90,8 | 5/4/5 | 11/13/12 | 93 (CPU) |
| B1c-wd | 3 | 50/50/50 | 45/43/48 | trần/trần/trần (còn tăng) | 5,47 → 0,08 | 46,2 / 86,7 / 89,4 / 91,2 | 6/5/6 | 17/13/12 | 93 (CPU) |
| B1wd + B | 3 | 44/50/50 | 34/41/49 | early/trần/trần (còn tăng) | 6,28 → 0,36 | 42,3 / 85,7 / 89,2 / 91,6 | 6/7/7 | 17/19/21 | 58 (CPU) |
| B2 | 3 | 36/19/18 | 26/9/8 | early/early/early | 4,18 → 0,12 | 73,0 / 91,5 / 91,9 / 92,5 | 2/3/3 | 7/4/6 | 105 (GPU Kaggle) |
| B2 + A | 3 | 23/30/26 | 13/20/16 | early/early/early | 4,31 → 0,13 | 77,1 / 91,7 / 92,3 / 92,8 | 2/3/2 | 5/8/6 | 112 (GPU Kaggle) |
| B2 + B | 3 | 34/22/18 | 24/12/8 | early/early/early | 4,66 → 0,20 | 67,2 / 91,8 / 92,0 / 92,9 | 3/3/3 | 9/5/7 | 120 (GPU Kaggle) |
| B2 + A + B | 3 | 32/42/28 | 22/32/18 | early/early/early | 4,91 → 0,13 | 64,6 / 91,2 / 92,0 / 93,0 | 3/3/3 | 8/8/8 | 121 (GPU Kaggle) |
| B3 | 3 | 30/30/22 | 20/20/12 | early/early/early | 4,59 → 0,03 | 64,4 / 91,2 / 91,6 / 92,1 | 3/3/3 | 5/8/5 | 77 (GPU Kaggle) |
| B3 + B | 3 | 39/46/50 | 29/36/45 | early/early/trần | 5,29 → 0,04 | 54,1 / 91,0 / 91,5 / 92,5 | 3/3/4 | 8/7/12 | 98 (GPU Kaggle) |

## T2. CRF: ma trận chuyển (seed 42) và nhãn I- không hợp lệ (dev, cộng 3 seed)

Khởi tạo: uniform(−0,1; 0,1). "Không hợp lệ" = chuyển → I-x mà nhãn trước không phải B-x/I-x. Sửa IOB = đổi I-x lạc thành B-x, chấm lại Slot F1 strict (trung bình 3 seed).

| Họ | B-x→I-x | I-x→I-x | →I không hợp lệ (TB / max) | start→I | max |trans| | I- không hợp lệ / tổng I- | Slot F1 → sau sửa IOB (Δ) |
|---|---|---|---|---|---|---|---|
| B1 (patience 5) | +1,06 | +0,41 | -0,81 / +0,05 | -1,01 | 3,57 | 25 / 10.433 | 85,68 → 85,60 (-0,08) |
| B1 (patience 10) | +0,92 | +0,36 | -0,66 / +0,06 | -0,72 | 2,94 | 12 / 10.448 | 86,29 → 86,25 (-0,04) |
| B1wd | +1,30 | +0,52 | -1,62 / -0,08 | -2,31 | 5,28 | 4 / 10.372 | 86,72 → 86,73 (+0,00) |
| B1c | +1,05 | +0,46 | -0,86 / +0,06 | -0,93 | 3,84 | 18 / 10.467 | 86,36 → 86,26 (-0,10) |
| B1c-wd | +1,37 | +0,62 | -1,81 / -0,09 | -2,40 | 6,91 | 8 / 10.392 | 87,10 → 87,09 (-0,01) |
| B1wd + B | +1,41 | +0,60 | -2,52 / -0,13 | -3,35 | 6,27 | 7 / 10.393 | 87,55 → 87,54 (-0,01) |
| B2 | +0,04 | +0,01 | -0,06 / +0,08 | -0,05 | 0,20 | 96 / 10.707 | 88,77 → 88,32 (-0,45) |
| B2 + A | +0,03 | +0,01 | -0,04 / +0,08 | -0,04 | 0,19 | 115 / 10.741 | 89,19 → 88,65 (-0,54) |
| B2 + B | +0,05 | +0,01 | -0,06 / +0,08 | -0,05 | 0,22 | 131 / 10.673 | 89,10 → 88,55 (-0,56) |
| B2 + A + B | +0,05 | +0,01 | -0,06 / +0,08 | -0,05 | 0,24 | 96 / 10.801 | 89,47 → 89,05 (-0,42) |
| B3 | +0,04 | +0,00 | -0,06 / +0,07 | -0,05 | 0,20 | 118 / 10.774 | 87,40 → 86,81 (-0,59) |
| B3 + B | +0,05 | +0,01 | -0,08 / +0,07 | -0,06 | 0,24 | 106 / 10.706 | 88,07 → 87,59 (-0,48) |

## T3. Số tham số (checkpoint seed 42)

Embedding = `emb.*` / `enc.embeddings.*`; encoder = BiLSTM (+ char-CNN) hoặc các lớp Transformer + pooler; head + CRF = attention pooling, head intent/slot, CRF.

| Mô hình | Tổng | Embedding | Encoder | Head + CRF | % embedding | Đơn vị đầu vào | Pretrain | Giây/epoch |
|---|---|---|---|---|---|---|---|---|
| B1wd | 1,21M | 0,36M | 0,73M | 113,6K | 30% | âm tiết (từ điển đóng) | không | 110 (CPU) |
| B1c-wd | 1,28M | 0,36M | 0,80M | 113,6K | 29% | âm tiết + ký tự (char-CNN) | không | 93 (CPU) |
| B2 | 278,16M | 192,40M | 85,65M | 118,2K | 69% | subword SentencePiece | có | 105 (GPU Kaggle) |
| B3 | 135,12M | 49,35M | 85,65M | 118,2K | 37% | từ (underthesea) + BPE | có | 77 (GPU Kaggle) |

## T4. Lịch LR tại checkpoint được giữ

Tính lại từ code + config (`get_linear_schedule_with_warmup`, warmup 0, tổng 50 × 421 bước; B1 LR hằng). Σ lr = tổng LR qua các bước. Với Adam, mỗi bước thường dịch một tham số không quá cỡ lr (xấu nhất ≈ (1−β1)/√(1−β2)·lr ≈ 3,2·lr), nên Σ lr là thước đo cỡ của quãng đường tối đa một tham số có thể đi.

| Họ | Seed | Best epoch | Epoch đã chạy | LR tại best (% đỉnh) | Σ lr tới best | Σ lr tới hết run |
|---|---|---|---|---|---|---|
| B1wd | 42 | 31 | 41 | 100% | 13,05 | 17,26 |
| B1wd | 43 | 36 | 46 | 100% | 15,16 | 19,37 |
| B1wd | 44 | 25 | 35 | 100% | 10,52 | 14,73 |
| B1wd + B | 42 | 34 | 44 | 100% | 14,31 | 18,52 |
| B1wd + B | 43 | 41 | 50 | 100% | 17,26 | 21,05 |
| B1wd + B | 44 | 49 | 50 | 100% | 20,63 | 21,05 |
| B2 | 42 | 26 | 36 | 48% | 0,32 | 0,39 |
| B2 | 43 | 9 | 19 | 82% | 0,14 | 0,26 |
| B2 | 44 | 8 | 18 | 84% | 0,12 | 0,25 |
| B2 + A + B | 42 | 22 | 32 | 56% | 0,29 | 0,37 |
| B2 + A + B | 43 | 32 | 42 | 36% | 0,37 | 0,41 |
| B2 + A + B | 44 | 18 | 28 | 64% | 0,25 | 0,34 |
| B3 | 42 | 20 | 30 | 60% | 0,27 | 0,35 |
| B3 | 43 | 20 | 30 | 60% | 0,27 | 0,35 |
| B3 | 44 | 12 | 22 | 76% | 0,18 | 0,29 |
| B3 + B | 42 | 29 | 39 | 42% | 0,35 | 0,40 |
| B3 + B | 43 | 36 | 46 | 28% | 0,39 | 0,42 |
| B3 + B | 44 | 45 | 50 | 10% | 0,42 | 0,42 |

## T5. Probe `<unk>` (seed 42)

Dựng lại mô hình lúc khởi tạo (`set_seed` rồi dựng như `train.py`), so với checkpoint (fp16). Tự kiểm: hàng `<pad>` phải không đổi và > 99% hàng từ vựng phải đổi; nếu không, kết quả bị loại.

| Họ | Vector `<unk>` có đổi? | ‖Δ `<unk>`‖₂ | Trung vị ‖Δ‖₂ các từ khác | % hàng từ vựng đổi | Ghi chú |
|---|---|---|---|---|---|
| B1 (patience 5) | **không (y nguyên lúc khởi tạo)** | 0,000 | 1,707 | 100,00% | tự kiểm đạt |
| B1wd | có | 6,066 | 2,196 | 100,00% | tự kiểm đạt |
| B1c | **không (y nguyên lúc khởi tạo)** | 0,000 | 1,713 | 100,00% | tự kiểm đạt |
| B1c-wd | có | 9,299 | 2,421 | 100,00% | tự kiểm đạt |

## Kiểm tra hồi quy (so với `docs/phan_tich_yeu_cau_gv.md` §3)

| Kiểm tra | Được | Mong đợi | Kết quả |
|---|---|---|---|
| B2 s42 Σlr tại best | 0.32 | 0.32 | ĐẠT |
| B2 s42 Σlr tới hết run | 0.39 | 0.39 | ĐẠT |
| I- không hợp lệ B1wd | (4, 10372) | (4, 10372) | ĐẠT |
| I- không hợp lệ B2 | (96, 10707) | (96, 10707) | ĐẠT |
| I- không hợp lệ B3 | (118, 10774) | (118, 10774) | ĐẠT |
| I- không hợp lệ B2 + A + B | (96, 10801) | (96, 10801) | ĐẠT |
| best epoch B3 + B | [29, 36, 45] | [29, 36, 45] | ĐẠT |
| loss/batch tại best B1wd | 0.22 | 0.22 | ĐẠT |
| run có augment chạm trần | ['B1wd + B s43', 'B1wd + B s44', 'B3 + B s44'] | ['B1wd + B s43', 'B1wd + B s44', 'B3 + B s44'] | ĐẠT |
| run không augment chạm trần | ['B1c-wd s42', 'B1c-wd s43', 'B1c-wd s44'] | ['B1c-wd s42', 'B1c-wd s43', 'B1c-wd s44'] | ĐẠT |
| select ep1 B1wd | 52.3 | 52.3 | ĐẠT |
| select ep1 B2 | 73.0 | 73.0 | ĐẠT |
| select ep1 B3 | 64.4 | 64.4 | ĐẠT |
| B1wd B→I | 1.3 | 1.3 | ĐẠT |
| B1wd không hợp lệ TB | -1.62 | -1.62 | ĐẠT |
| B1wd start→I | -2.31 | -2.31 | ĐẠT |
| B2 B→I | 0.04 | 0.04 | ĐẠT |
| B2 không hợp lệ TB | -0.06 | -0.06 | ĐẠT |
| ΔF1 sửa IOB B2 ∈ [−0,60; −0,41] | -0.45 | [-0.60,-0.41] | ĐẠT |
| ΔF1 sửa IOB B3 ∈ [−0,60; −0,41] | -0.59 | [-0.60,-0.41] | ĐẠT |
| ΔF1 sửa IOB B2 + A + B ∈ [−0,60; −0,41] | -0.42 | [-0.60,-0.41] | ĐẠT |
| ΔF1 sửa IOB B3 + B ∈ [−0,60; −0,41] | -0.48 | [-0.60,-0.41] | ĐẠT |
