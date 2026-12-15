# P0-B: kết quả cài đặt và kiểm tra (12/12/2026)

Spec: `docs/spec_p0b_instrumentation.md`, đã duyệt cả 4 điểm ở §9.
Phần cài đặt và các điểm khác spec: xem §11 của spec.

## 1. Unit test

`python -I -X utf8 tests/test_p0b.py` cho **10/10 đạt**. Chạy `pytest tests` cho **17/17 đạt** (10 test mới, 7 test cũ).

| # | Nội dung | Kết quả |
|---|---|---|
| U1 | Mỗi tham số thuộc đúng 1 nhóm (B1, B1c, RoBERTa 2 lớp khởi tạo ngẫu nhiên). Tên lạ thì báo lỗi | Đạt |
| U2 | Optimizer 4 nhóm cùng LR so với optimizer 1 nhóm cũ: 20 bước, tham số bằng nhau bit-exact. Kiểm tra cho Adam (B1), AdamW + lịch tuyến tính (Transformer), và cả hai cách cài `foreach` True/False (mặc định trên GPU/CPU). Có đối chứng âm: đổi `head_lr` thì tham số phải khác | Đạt |
| U3 | LR từng nhóm với `head_lr`, `crf_lr`, `llrd`. Nhóm không decay đúng bằng bias và LayerNorm (gồm `bias_ih`/`bias_hh` của LSTM). Các khóa chỉ dành cho Transformer báo lỗi khi dùng cho B1. Có cột `lr_encoder_min` khi bật LLRD | Đạt |
| U4 | Lịch LR mới giống hệt lịch cũ ở mọi bước (warmup 0 và 3). Trần 2 epoch với `lr_schedule_epochs` 4 đi đúng lịch 4 epoch. `warmup_ratio` 0,1 / 0,15 / 0,12 cho 2 / 3 / 3 bước | Đạt |
| U5 | Mọi phép đo (grad-norm, snapshot, tỉ lệ cập nhật, thống kê CRF, `env_info`, dev loss) không đổi trạng thái RNG, tham số hay gradient | Đạt |
| U6 | $\sum_G g_G^2 = g_{\text{total}}^2$ so với giá trị `clip_grad_norm_` trả về, sai số tương đối dưới 1e-6. Encoder² = Σ lớp² + pooler². Tỉ lệ cập nhật đúng với một Δ biết trước | Đạt |
| U7 | `crf_stats` trên B1wd seed 42 cho lại đúng bảng T2: B→I 1,30; sai luật −1,62; start→I −2,31 | Đạt |
| Phụ | Dev loss theo câu không phụ thuộc batch size và khớp CE/NLL tính trên cả tập. Dự đoán có và không `with_loss` giống nhau. `patience` null/0 nghĩa là tắt early stopping | Đạt |

## 2. Hồi quy trên CPU

Code cũ được chép ra scratchpad trước khi sửa. Hai bản code chạy song song trên cùng máy, `--threads 3`, seed 42.

| # | Kiểm tra | Kết quả |
|---|---|---|
| R1 | B1wd, trần 2 epoch | **Giống hệt bit**: 6 cột cũ của `train_log.csv` (trừ `sec`, là thời gian), thứ tự 7 cột cũ, `pred_dev.jsonl`, `pred_dev_nodiac.jsonl`, metrics dev, và cả `model.pt` |
| R2 | B1c-wd, 1 epoch (đi qua char-CNN) | **Giống hệt bit**, cùng các tiêu chí như R1 |
| R3 | R1 so với log lịch sử B1wd seed 42 (`b1_bilstm_wd_s42_1209-163014`) | Chỉ để tham khảo, **lệch rất nhỏ**. Loss epoch 1: 2355,218701 so với 2355,218612 (lệch tương đối 4·10⁻⁸). Select epoch 2: 0,7705 so với 0,7716. Run lịch sử không ghi số thread, và trên CPU kết quả phụ thuộc số thread. Vì thế từ nay `env.json` ghi `cpu_threads` |
| R4 | `scripts/training_dynamics.py` (bản đầy đủ, có trọng số) sau khi chuyển hàm CRF | **22/22 đạt**. JSON chỉ khác bản `--skip-weights` trước ở mục `crf` theo từng run, là mục chỉ có khi đọc trọng số |

Code mới, khi chạy với `--no_test`, không tạo `pred_test.jsonl` và `metrics.json` không có khóa `test`. Các file `pred_test.jsonl` do code cũ sinh trong scratchpad đã bị xóa mà không đọc.

**Kiểm tra chéo cột `loss`:** $421 \times (0{,}5 \times 2{,}3752 + 0{,}5 \times 8{,}8135) = 2355{,}22$, đúng bằng cột `loss` của epoch 1. Như vậy cột cũ chính là tổng theo batch của $c \cdot \text{CE} + (1-c) \cdot \text{NLL}$.

## 3. Log mới của B1wd (2 epoch đầu, CPU) [KC]

| Epoch | CE train | NLL train | CE dev | NLL dev | gnorm TB / max | % bước bị clip | CRF B→I | CRF sai luật | max\|T\| |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2,375 | 8,814 | 1,535 | 9,350 | 2,98 / 14,02 | 6,4% | +0,16 | −0,12 | 0,55 |
| 2 | 0,807 | 3,086 | 0,520 | 4,619 | 2,54 / 4,66 | 0% | +0,29 | −0,25 | 0,96 |

**Bước cuối epoch 2 (bước 842):**

| Nhóm | Grad-norm | Tỉ lệ cập nhật ‖Δθ‖/‖θ‖ |
|---|---|---|
| embedding | 0,13 | 2,3·10⁻⁴ |
| encoder | 1,79 | 3,1·10⁻³ |
| head | 1,33 | 3,9·10⁻³ |
| crf | 0,19 | 1,4·10⁻³ |

**Nhận xét sơ bộ:**
- Chỉ 2 epoch, 1 seed. Đây là [ĐX], chưa đủ để kết luận.
- NLL của CRF lớn gấp khoảng 4 lần CE. Với c = 0,5, phần slot vì thế chiếm khoảng 80% loss. Điều này khớp với ghi chú ở §2.1 chương 2 (NLL tăng theo độ dài câu). Giờ đã đo được trực tiếp, kể cả theo từng epoch.
- Tỉ lệ cập nhật của embedding nhỏ hơn encoder khoảng 13 lần, nhưng **không phải vì bước cập nhật nhỏ hơn**. Tách tỉ lệ ra thành tử và mẫu, với ‖θ‖ lấy từ checkpoint cuối epoch 2:
  - Bước cập nhật trên mỗi phần tử gần như bằng nhau ở mọi nhóm, RMS khoảng 2,3–2,5·10⁻⁴ (CRF 3,7·10⁻⁴). Adam chuẩn hóa mỗi phần tử về cỡ LR.
  - Khác biệt nằm ở mẫu số: embedding khởi tạo N(0, 1) nên RMS mỗi phần tử khoảng 1,0, còn encoder chỉ khoảng 0,07.
  - Vì vậy, khi đọc ‖Δθ‖/‖θ‖ trong báo cáo, cần nói rõ thang khởi tạo của từng nhóm. (Ban đầu mình giải thích là "mỗi batch chỉ chạm ít hàng embedding". Phép tách trên cho thấy giải thích đó sai.)
- CRF của B1 học ngay từ epoch đầu: B→I tăng và chuyển sai luật giảm dần. Đây là mốc để so với B2 ở K1.

## 4. Smoke test trên Kaggle

Dataset private `ds201-slu-bundle` có version mới, sẵn sàng lúc 21:08 ngày 12/12. Kernel private `ds201-p0b-smoke` gồm 2 job K1, K2, chỉ chạy dev, không lưu model.

**Chi phí và môi trường:**
- Kernel chạy 535 giây, tức **khoảng 9 GPU-phút**. Spec dự trù 20.
- Output: `experiments/kaggle/ds201-p0b-smoke/` (runs.zip 115 KB cùng log). Không có file test nào.
- `env.json`: Tesla T4 (máy có 2 GPU, chỉ dùng 1), Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, cuDNN 92700.
- Đỉnh bộ nhớ GPU 6,38 GB trên 15,6 GB, đã gồm bản sao tham số để đo tỉ lệ cập nhật.

**K1** (B2 seed 42, trần 2 epoch, lịch LR theo 50 epoch):
- **Tái lập GĐ2 giống hệt bit.** Run so sánh: `b2_xlmr_s42_1208-133809`. Loss, dev intent, slot F1, utt và select của cả 2 epoch trùng **đến chữ số cuối**, ví dụ loss epoch 1 = 1925,7283606529236 ở cả hai run.
- Spec chỉ đòi gần đúng (vì GPU không tất định và phiên bản thư viện có thể đã khác), nhưng kết quả thực tế giống hệt.
- Như vậy, trên GPU, đường AdamW chia 4 nhóm cộng lịch LR cộng phần log không làm đổi gì.
- LR ghi lại khớp lý thuyết: $4 \cdot 10^{-5} \cdot (21050 - 420)/21050 = 3{,}920 \cdot 10^{-5}$ ở bước 421.
- Mỗi epoch mất 101,7 và 103,1 giây, so với 100,5 và 101,7 giây ở GĐ2. Phần log tốn thêm khoảng 1–1,5%.

**K2** (như K1, thêm `head_lr = crf_lr = 1e-3`): cơ chế hoạt động đúng. LR của head/CRF là 9,80·10⁻⁴ ở cuối epoch 1, giảm tuyến tính cùng lịch với encoder. `crf_max_abs` vượt 0,2 ngay epoch 1.

| | K1: LR chung 4e-5 | K2: LR head/CRF 1e-3 | B1wd (CPU, Adam 1e-3), mốc so |
|---|---|---|---|
| CRF max\|T\| ep 1 → 2 | 0,116 → 0,126 | 0,441 → 0,696 | 0,55 → 0,96 |
| CRF B→I ep 1 → 2 | +0,005 → +0,010 | +0,119 → +0,187 | +0,16 → +0,29 |
| CRF sai luật ep 1 → 2 | −0,009 → −0,017 | −0,109 → −0,150 | −0,12 → −0,25 |
| ‖Δθ‖/‖θ‖ của CRF (bước 50 → 842) | 3,9·10⁻⁴ → 2,6·10⁻⁴ | 7,9·10⁻³ → 7,7·10⁻⁴ | 5,8·10⁻³ → 1,4·10⁻³ |
| select dev ep 1 / ep 2 | 69,45 / 88,32 | 88,25 / 90,56 | 56,82 / 77,05 |

**Phát hiện mới [KC, 1 seed, 2 epoch]:**
1. **Sự cố CRF giờ đo được trực tiếp, theo từng epoch.**
   - Với LR chung 4e-5, ma trận chuyển gần như đứng yên: max|T| chỉ tăng từ mức khởi tạo khoảng 0,1 lên 0,126 sau 842 bước.
   - Tỉ lệ cập nhật của CRF nhỏ hơn khi dùng LR riêng khoảng 20 lần ở bước 50.
   - Trước đây sự cố chỉ suy ra gián tiếp từ trọng số cuối (bảng T2).
2. **B2 bị clip ở 100% số bước** trong cả 2 epoch, ở cả K1 lẫn K2.
   - Grad-norm trước clipping trung bình 26,7 (epoch 1) và 17,9 (epoch 2), trong khi `max_grad_norm` = 1,0. B1 (ngưỡng 5) chỉ bị clip 6% số bước ở epoch 1 và 0% ở epoch 2.
   - Hệ quả: mọi bước của B2 thực chất dùng gradient đã chuẩn hóa về norm 1. Đây là chi tiết cần đưa vào chương 3 (§3.2 clipping).
   - Có nên đổi ngưỡng hay không là câu hỏi cho P0-4 [ĐX], chưa kết luận ở đây.
3. **Grad-norm theo lớp** (K1, bước 50): các lớp 0–3 có norm khoảng 6,7–7,7, các lớp 7–8 khoảng 4,3–4,8, rồi các lớp 10–11 lại lên khoảng 7,3. Không giảm đơn điệu theo độ sâu. Đủ để vẽ hình "gradient qua các lớp" cho chương 3 và E1 của B4.
4. **K2 hội tụ sớm hơn hẳn K1:** select epoch 1 là 88,25 so với 69,45.
   - Đây là smoke test 1 seed, 2 epoch, **không phải thí nghiệm**. Không dùng số này để chọn cấu hình.
   - K2 có một đỉnh grad-norm rất lớn: 6.684 ở epoch 2, so với tối đa 357 ở K1.
   - R4 trong P0-4 sẽ kiểm tra đúng câu hỏi này với 3 seed và luật chọn đặt trước.

## 5. Lưu ý cho các bước sau

- **`scripts/training_dynamics.py` (P0-A) giờ bỏ qua run `p0b_smoke_*`.** Nó tự quét `experiments/kaggle/*/unz/runs/` và ban đầu đã gom 2 run smoke vào nhóm "run 1 seed (grid)". Đã sửa và chạy lại: 22/22 đạt, danh sách run 1 seed giống hệt trước P0-B.
- **Lịch LR trong `training_dynamics.py` được tính lại từ config** theo công thức cũ (lịch = `epochs`), nên sẽ sai với các run dùng `lr_schedule_epochs`, `warmup_ratio` hoặc `llrd`. Phân tích P0-4 phải đọc LR **đã ghi** trong `train_steps.csv` và `train_log.csv`, không tính lại.
- **Tỉ lệ ‖Δθ‖/‖θ‖ phụ thuộc thang khởi tạo** của từng nhóm (§3). Khi so giữa các nhóm, nên báo kèm bước cập nhật tuyệt đối trên mỗi phần tử.
- **Tái lập trên CPU cần cùng số thread.** `env.json` giờ ghi `cpu_threads`.
