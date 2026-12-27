# Các ablation cuối: học chung, CRF, kiến trúc

> Tập dev, 3 seed (42, 43, 44), trung bình ± độ lệch chuẩn. Không chấm test, không đổi mô hình cuối (R4).
> Số lấy từ `docs/ablation_cuoi.json`, sinh bằng `scripts/ablation_analysis.py`. Mỗi ablation huấn luyện lại từ đầu.

## 1. Câu hỏi và cách làm

| Mã | Câu hỏi | So sánh |
|---|---|---|
| A1 | Học chung intent và slot có tốt hơn hai mô hình riêng không? | B1wd so với cặp {chỉ intent, chỉ slot} |
| A2 | CRF có ích ngay từ lúc huấn luyện không? | B1wd so với B1wd không CRF |
| A3 | XLM-R hơn BiLSTM nhờ kiến trúc Transformer hay nhờ thứ khác (pretraining, kích thước)? | B1wd so với Transformer nhỏ học từ đầu; XLM-R so với Transformer nhỏ |

- Mốc so sánh: B1wd (`b1_bilstm_wd`) và B2 (`b2_xlmr`), đều huấn luyện trên câu sạch. Mọi thứ không nêu dưới đây giữ như B1wd: embedding 200 chiều, word dropout 0,1, Adam LR hằng, batch 32, tối đa 50 epoch, patience 10.
- **A1:** chỉ intent dùng hệ số loss c = 1, chỉ slot dùng c = 0. Cùng kiến trúc, cùng khởi tạo với B1wd. Ngưỡng clip đặt 10 thay vì 5, vì loss đơn nhiệm lớn gấp đôi loss chung.
- **A2:** cố định mọi điểm chuyển của CRF bằng 0. Khi đó NLL đúng bằng tổng cross-entropy từng token và Viterbi đúng bằng argmax, nên phép so chỉ khác một yếu tố.
- **A3:** thay khối BiLSTM bằng Transformer encoder tự cài (`slu/models/small_transformer.py`): d = 200, 4 head, FFN 512, 2 lớp, khoảng 734 nghìn tham số encoder, xấp xỉ BiLSTM (733 nghìn). Tinh chỉnh bằng lưới 4 cấu hình trên seed 42, bằng số cấu hình đã thử cho BiLSTM.
- **Kiểm định:** paired bootstrap theo câu, 10.000 lần, hai phía, hiệu chỉnh Holm (α = 0,05) trên 5 so sánh chính chọn trước khi chạy. Khoảng tin cậy chứa 0 thì kết luận là "chưa phân biệt được", không phải "bằng nhau".

## 2. Kết quả

| Hệ | Intent Acc | Slot F1 | Utt Acc | Nhãn I- sai luật (tổng 3 seed) |
|---|---|---|---|---|
| Joint (B1wd) | 95,57 ± 0,04 | 86,72 ± 0,05 | 72,53 ± 0,35 | 4 / 10.372 |
| Hai mô hình tách riêng | 95,52 ± 0,18 | 86,96 ± 0,22 | 72,77 ± 0,23 | 7 / 10.503 |
| B1wd không CRF | 95,71 ± 0,43 | 85,24 ± 0,41 | 70,41 ± 0,27 | 291 / 10.299 |
| Transformer nhỏ | 95,45 ± 0,51 | 86,28 ± 0,16 | 71,12 ± 0,23 | 156 / 10.347 |
| XLM-R (B2) | 96,21 ± 0,04 | 88,76 ± 0,22 | 76,44 ± 0,36 | 96 / 10.708 |

Lưới Transformer nhỏ (seed 42, trung bình Intent Acc và Slot F1): LR 1e-3: 90,50 (2 lớp), 89,33 (4 lớp); LR 3e-4: **90,67** (2 lớp), 90,36 (4 lớp).

| # | Hiệu | Độ đo | Kết quả [KTC 95%] | p Holm | Kết luận |
|---|---|---|---|---|---|
| P1 | joint − tách riêng | Intent Acc | +0,05 [−0,49; +0,59] | 0,894 | Chưa phân biệt được |
| P2 | joint − tách riêng | Slot F1 | −0,24 [−0,75; +0,25] | 0,703 | Chưa phân biệt được |
| P3 | có CRF − không CRF | Slot F1 | **+1,49 [+0,98; +2,01]** | 0,001 | CRF tốt hơn |
| P4 | BiLSTM − Transformer nhỏ | Slot F1 | +0,45 [−0,29; +1,16] | 0,678 | Chưa phân biệt được |
| P5 | XLM-R − Transformer nhỏ | Slot F1 | **+2,48 [+1,71; +3,25]** | 0,001 | XLM-R tốt hơn |

**So với dự đoán ghi trước khi chạy** (cả năm hiệu đều được dự đoán dương hoặc quanh 0): P3 và P5 đúng, trong đó P5 lớn hơn XLM-R − BiLSTM (+2,04). P1, P2 và P4 không đủ bằng chứng để xác nhận.

**Cách đọc:**
- **A1.** Trên BiLSTM, chưa thấy học chung làm tăng độ chính xác. Lý do dùng joint còn lại là chi phí: một mô hình thay vì hai, tức khoảng một nửa số tham số. Mục 4 đo lại câu hỏi này trên XLM-R.
- **A2.** CRF học cùng BiLSTM tăng Slot F1 khoảng 1,5 điểm.
- **A3.** Chưa thấy Transformer nhỏ hơn BiLSTM, còn XLM-R hơn Transformer nhỏ 2,48 điểm. Vậy riêng kiến trúc Transformer, ở kích thước này, không giải thích được phần hơn của XLM-R. Vẫn không tách được pretraining khỏi kích thước.

**Kiểm tra thêm (không nằm trong 5 so sánh chính, chỉ để tham khảo):** nếu đổi mọi nhãn I- sai luật thành B- rồi mới chấm, hiệu của P3 là +2,79 [+2,20; +3,41]. Phần lợi của CRF không phải do cách chấm strict.

**Hạn chế:** LR thắng lưới của Transformer nhỏ (3e-4) nằm ở mép dưới của lưới, nên LR thấp hơn có thể còn tốt hơn (mục 3 kiểm tra việc này). Gradient của Transformer nhỏ bị clip ở 32–53% số bước với ngưỡng 5 lấy từ B1wd. Bootstrap chỉ phản ánh dao động do chọn câu, không phản ánh dao động giữa các seed.

## 3. Kiểm tra độ nhạy theo learning rate

> Làm sau khi đã có kết quả ở mục 2, mang tính thăm dò, không hiệu chỉnh cho nhiều so sánh. Số lấy từ khóa `edge` của `docs/ablation_cuoi.json`.

Learning rate ở mục 2 nằm ở biên lưới của cả hai mô hình tự cài, nên nhóm thử thêm LR ngoài lưới và thử lịch warmup 10% rồi giảm tuyến tính về 0 trong 40 epoch. Một lượt (`edge_tf_lr0.0001_l4`) dừng giữa chừng ở epoch 22/50 vì không đủ thời gian, lúc đó điểm chọn là 89,56; lượt này không có trong bảng.

Điểm chọn ở seed 42 (trung bình Intent Acc và Slot F1):

| Mô hình | Mốc (mục 2) | LR ra ngoài lưới | Warmup rồi giảm LR |
|---|---|---|---|
| BiLSTM | 91,14 | LR 2e-3: **91,26** | LR đỉnh 1e-3: 91,19 |
| Transformer nhỏ | 90,67 | LR 1e-4: 90,29 | LR đỉnh 1e-3: **91,47**; 3e-4: 90,82 |

Lấy cấu hình có điểm chọn cao nhất của mỗi mô hình, tức `edge_b1wd_lr0.002` và `edge_tf_sched_lr0.001`. Kết quả 3 seed:

| Hệ | Intent Acc | Slot F1 | Utt Acc | Nhãn I- sai luật (tổng 3 seed) |
|---|---|---|---|---|
| BiLSTM, mốc | 95,57 ± 0,04 | 86,72 ± 0,05 | 72,53 ± 0,35 | 4 / 10.372 |
| BiLSTM, LR 2e-3 | 95,38 ± 0,16 | 86,84 ± 0,20 | 72,56 ± 0,63 | 2 / 10.376 |
| BiLSTM, warmup rồi giảm LR | 95,36 ± 0,08 | 87,03 ± 0,10 | 72,49 ± 0,33 | 5 / 10.395 |
| Transformer nhỏ, mốc | 95,45 ± 0,51 | 86,28 ± 0,16 | 71,12 ± 0,23 | 156 / 10.347 |
| Transformer nhỏ, warmup rồi giảm LR | 95,81 ± 0,23 | 87,20 ± 0,20 | 73,24 ± 0,25 | 73 / 10.426 |
| XLM-R (B2) | 96,21 ± 0,04 | 88,76 ± 0,22 | 76,44 ± 0,36 | 96 / 10.708 |

| Hiệu Slot F1 | Kết quả [KTC 95%] | Kết luận | Ở mục 2 |
|---|---|---|---|
| BiLSTM tốt nhất − Transformer nhỏ tốt nhất | −0,37 [−1,07; +0,33] | Chưa phân biệt được | +0,45 (P4) |
| XLM-R − Transformer nhỏ tốt nhất | **+1,55 [+0,79; +2,32]** | XLM-R tốt hơn | +2,48 (P5) |
| XLM-R − BiLSTM tốt nhất | **+1,92 [+1,19; +2,65]** | XLM-R tốt hơn | +2,04 |
| Cùng lịch và cùng LR đỉnh: BiLSTM − Transformer nhỏ | −0,17 [−0,87; +0,53] | Chưa phân biệt được | |
| Transformer nhỏ: tốt nhất − mốc | **+0,93 [+0,41; +1,43]** | Cấu hình mới tốt hơn | |
| BiLSTM: tốt nhất − mốc | +0,11 [−0,44; +0,68] | Chưa phân biệt được | |

**Cách đọc:**
- Không kết luận nào ở mục 2 bị đảo. P4 đổi dấu nhưng vẫn chưa phân biệt được. P5 nhỏ đi nhưng XLM-R vẫn hơn.
- Một phần của hiệu P5 đến từ cách huấn luyện: chỉ đổi lịch learning rate (đỉnh 1e-3 thay cho 3e-4 hằng, có warmup và giảm dần, chạy đủ 40 epoch), Transformer nhỏ đã tăng 0,93 điểm. XLM-R vốn được huấn luyện với learning rate giảm dần, nên phép so khi cả hai cùng có lịch công bằng hơn.

**Hạn chế:** cấu hình thắng vẫn nằm ở biên của phần đã thử (LR 2e-3 ở BiLSTM, LR đỉnh 1e-3 ở Transformer nhỏ), và các lượt có lịch đạt điểm cao nhất ở epoch 34–38 trên 40. Nhóm không thử tiếp. Cấu hình được chọn theo một seed.

## 4. Học chung so với tách riêng trên mô hình cuối (XLM-R)

Mục 2 chỉ đo lợi ích của học chung trên BiLSTM. Mục này đo trên đúng mô hình được chọn (R4): huấn luyện riêng một mô hình chỉ đoán intent và một mô hình chỉ gán slot, 3 seed, trên GPU. Chỉ dùng train và dev, không chấm test, không đổi mô hình cuối.

| Config | Khác `p04_r4` ở đâu |
|---|---|
| `abl_r4_intent_only` | c = 1; ngưỡng clip 2,2222 (= 1/0,45); chọn checkpoint theo Intent Acc |
| `abl_r4_slot_only` | c = 0; ngưỡng clip 1,8182 (= 1/0,55); chọn checkpoint theo Slot F1 |

Ngưỡng clip tăng theo đúng tỷ lệ mà loss của từng nhiệm vụ tăng lên khi bỏ hệ số c. Hai so sánh được chọn trước khi chạy, hiệu chỉnh Holm riêng trên hai so sánh này. Utt Acc của cặp tách riêng ghép intent của mô hình này với slot của mô hình kia, cùng seed. Số lấy từ khóa `r4_joint` của `docs/ablation_cuoi.json`.

| Hệ (XLM-R, cấu hình R4) | Intent Acc | Slot F1 | Utt Acc | Nhãn I- sai luật (tổng 3 seed) |
|---|---|---|---|---|
| Học chung (R4) | 96,35 ± 0,11 | 89,67 ± 0,26 | 77,76 ± 0,51 | 5 / 10.823 |
| Hai mô hình tách riêng | 96,54 ± 0,31 | 89,88 ± 0,08 | 78,02 ± 0,35 | 5 / 10.769 |

| # | Hiệu | Độ đo | Kết quả [KTC 95%] | p Holm | Kết luận |
|---|---|---|---|---|---|
| P6 | học chung − tách riêng | Intent Acc | −0,19 [−0,66; +0,28] | 0,802 | Chưa phân biệt được |
| P7 | học chung − tách riêng | Slot F1 | −0,21 [−0,68; +0,28] | 0,802 | Chưa phân biệt được |

Utt Acc (chỉ để tham khảo): −0,26 [−1,15; +0,64].

**Cách đọc:**
- **So với dự đoán ghi trước khi chạy:** P6 được dự đoán dương nhỏ (0 đến 0,5) nhưng ra −0,19, nên không được xác nhận. P7 nằm trong khoảng dự đoán (−0,5 đến +0,5).
- **Trên cả BiLSTM lẫn XLM-R, chưa thấy học chung làm tăng độ chính xác.** Cũng chưa thấy nó làm giảm.
- **Lý do dùng học chung là chi phí.** Chỉ cần lưu và chạy một mô hình thay vì hai. Thời gian huấn luyện trên cùng loại GPU (Tesla T4): học chung trung bình 46 phút mỗi seed, hai mô hình riêng cộng lại 122 phút. Thời gian này phụ thuộc số epoch chạy tới lúc dừng sớm.

**Hạn chế:** đây là một phép so trên câu sạch của dev; chưa so hai cách trên câu nhiễu. Khoảng tin cậy kéo tới khoảng −0,7 điểm, nên không loại trừ được việc học chung kém hơn một chút.
