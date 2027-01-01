# Hiểu câu lệnh tiếng Việt: mô hình học sâu cho Intent Detection + Slot Filling

Đồ án môn **DS201 – Deep Learning trong Khoa học Dữ liệu**, Trường ĐH Công nghệ Thông tin (UIT – ĐHQG-HCM).

Bài toán **Spoken Language Understanding (SLU)** trên văn bản tiếng Việt: với mỗi câu lệnh (nhà thông minh, trợ lý ảo), mô hình làm **cùng lúc** hai việc:

- **Intent detection**: phân loại ý định của cả câu (28 intent).
- **Slot filling**: gán nhãn BIO cho từng âm tiết (54 loại slot).

Ví dụ: *"bật quạt trần phòng khách lúc 7 giờ"*. Intent là `bật thiết bị`. Slot: `quạt trần` là `device`, `phòng khách` là `living_space`, `7 giờ` là `time_at`.

Đồ án tập trung vào **các mô hình học sâu và quá trình huấn luyện chúng**:

- **Mô hình:** BiLSTM + attention + CRF và một Transformer nhỏ (đều tự cài), XLM-R + CRF và PhoBERT + CRF, trên cùng một khung joint.
- **Huấn luyện:** theo dõi hội tụ, gradient, ma trận chuyển của CRF; ghi lại các sự cố huấn luyện và cách sửa (vector `<unk>` không được học, CRF không được học vì learning rate quá nhỏ).
- **Tổng quát hóa:** vì dev/test lệch phân phối so với train, mô hình được đánh giá thêm trên giá trị slot chưa gặp và văn bản nhiễu (mất dấu, gõ Telex, viết tắt, nhiễu theo mẫu người thật từ ViLexNorm). Hai cách augmentation khi huấn luyện được dùng để cải thiện hai điểm yếu này.

## Kết quả chính

Đây là số liệu trên tập test VN-SLU, Slot F1, trung bình ± độ lệch chuẩn của 3 seed. Test chỉ được chấm **một lần**, sau khi đã khóa cấu hình trên dev.

| Cấu hình | Sạch | Nhiễu trộn 30% | Bỏ dấu 100% | ViLexNorm 3x | Recall giá trị lạ* |
|---|---|---|---|---|---|
| XLM-R + CRF (B2 gốc) | 81,8 ± 0,4 | 59,4 ± 1,5 | 14,7 ± 0,5 | 76,5 ± 1,3 | 70,2 ± 1,0 |
| B2 + huấn luyện chống nhiễu (B) | 82,0 ± 0,3 | 80,3 ± 0,9 | 71,8 ± 2,5 | 80,5 ± 0,3 | 70,4 ± 0,7 |
| B2 + thay giá trị slot (A) | 83,0 ± 0,4 | 59,9 ± 0,8 | 13,0 ± 1,5 | 77,1 ± 1,5 | 75,8 ± 1,3 |
| **B2 + A + B** | **83,3 ± 0,1** | **81,8 ± 0,2** | 75,3 ± 1,5 | **81,3 ± 0,3** | **77,3 ± 0,9** |
| B2 + A + B + LR riêng cho CRF (R4, mô hình cuối) | 83,5 ± 0,3 | 81,5 ± 0,9 | 73,1 ± 2,7 | 81,3 ± 0,1 | 76,6 ± 1,7 |
| PhoBERT + CRF (B3 gốc) | 81,2 ± 0,3 | 59,4 ± 1,1 | 13,7 ± 1,3 | 74,2 ± 0,4 | 70,5 ± 0,6 |
| BiLSTM + attention + CRF, có word dropout (B1wd) | 79,6 ± 0,3 | 70,3 ± 0,7 | 25,1 ± 0,7 | 75,0 ± 0,5 | 59,3 ± 0,4 |

\* Recall trên các span được thay bằng giá trị chưa gặp, đã chuẩn hóa theo độ dài span.

Ba điểm rút ra:

1. Mô hình **thuộc lòng giá trị slot**. Trên dev, khi gặp giá trị lạ, recall tụt khoảng 8–9 điểm ở XLM-R và PhoBERT, 14–16 điểm ở BiLSTM và 22 điểm ở B0.
2. Mô hình pretrained **rất mong manh với văn bản bẩn**. Chèn nhiễu khi huấn luyện đưa XLM-R từ 59,4 lên 80,3 ở nhiễu trộn 30%. Trên nhiễu theo mẫu người thật, cách này hơn hướng "sửa câu trước rồi mới hiểu" khoảng 2,5 điểm (bootstrap, có ý nghĩa thống kê).
3. Hai kỹ thuật **bổ trợ nhau**: ghép lại cho mô hình tốt nhất ở gần như mọi tập.

Mô hình cuối (XLM-R + CRF, augmentation A + B, learning rate riêng cho CRF) đạt trên test: Intent Acc 96,2, Slot F1 83,5, Utt Acc 66,2. Chi tiết xem [`docs/gd4_results.md`](docs/gd4_results.md) và [`docs/p04_results.md`](docs/p04_results.md).

### Phần hơn đến từ đâu

Mỗi hệ được huấn luyện riêng, đo trên **dev**, 3 seed, Slot F1. Khoảng tin cậy từ paired bootstrap theo câu.

| So sánh | Hiệu Slot F1 | KTC 95% | Kết luận |
|---|---|---|---|
| Học chung − hai mô hình tách riêng (BiLSTM) | −0,24 | [−0,75; +0,25] | Chưa phân biệt được |
| Học chung − hai mô hình tách riêng (XLM-R, mô hình cuối) | −0,21 | [−0,68; +0,28] | Chưa phân biệt được |
| Có CRF − không CRF (BiLSTM) | **+1,49** | [+0,98; +2,01] | CRF tốt hơn |
| BiLSTM − Transformer nhỏ tự cài | +0,45 | [−0,29; +1,16] | Chưa phân biệt được |
| XLM-R − Transformer nhỏ tự cài | **+2,48** | [+1,71; +3,25] | XLM-R tốt hơn |

Chưa thấy học chung làm tăng độ chính xác. Lợi ích của nó là chỉ cần một mô hình thay vì hai.

Riêng kiến trúc Transformer không giải thích được phần hơn của XLM-R. Phép so này không tách được pretraining khỏi kích thước mô hình.

Kiểm tra thêm, làm sau khi đã có bảng trên: khi Transformer nhỏ được huấn luyện với lịch learning rate khác (đỉnh 1e-3, warmup rồi giảm dần), Slot F1 của nó tăng 0,93 điểm và khoảng cách với XLM-R còn 1,55 điểm [+0,79; +2,32]. Không kết luận nào trong bảng bị đảo.

Cách làm và kết quả đầy đủ: [`docs/ablation_results.md`](docs/ablation_results.md).

### Tính khả thi cho nhà thông minh (IoT)

Hàm `to_command` trong `slu/command.py` đổi intent và slot thành lệnh cho thiết bị, rồi đóng thành bản tin MQTT. Ví dụ *"tắt quạt trần phòng ngủ sau 30 phút"* thành `home/phong_ngu/quat_tran/set {"action": "off", "after_min": 30}`. Câu thiếu thiết bị hoặc có độ tin cậy dưới ngưỡng thì hệ thống hỏi lại.

Bảng dưới đo trên 409 câu nhà thông minh của **dev**, trung bình 3 seed. Lệnh chỉ được tính đúng khi trùng hoàn toàn với lệnh dựng từ nhãn. Thời gian là trung vị khi chỉ dùng một nhân hiệu năng (nhân mạnh) hoặc một nhân tiết kiệm điện (nhân yếu) của CPU laptop i7-13700H.

| Hệ | File (MB) | RAM (MB) | Thời gian mỗi câu (ms), nhân mạnh / nhân yếu | Lệnh đúng, câu sạch (%) | Lệnh đúng, nhiễu trộn 30% (%) |
|---|---|---|---|---|---|
| BiLSTM | 4,9 | 252 | 2,6 / 5,2 | 93,6 | 72,8 |
| BiLSTM + sửa câu trước | 4,9 | 268 | 2,7 / 5,4 | 93,6 | 93,5 |
| XLM-R | 1.133 | 1.895 | 44 / 96 | 95,4 | 52,4 |
| Mô hình cuối (R4) | 1.133 | 1.895 | 44 / 96 | 95,6 | 94,4 |
| XLM-R + A + B, cắt từ điển và 8 bit | 188 | 769 | 32 / 68 | 95,4 | 94,5 |

Đặt ngưỡng tin cậy thì hệ thống hỏi lại thay vì gửi lệnh không chắc. Ở nhiễu trộn 30% với ngưỡng 0,9, bản nén của XLM-R + A + B gửi sai 3,0% số câu và hỏi lại 10,6%; BiLSTM gửi sai 2,6% nhưng phải hỏi lại 49,2%.

Phép nén được thử trên XLM-R + A + B, cùng kiến trúc và số tham số với mô hình cuối. Chưa đo trên thiết bị IoT thật. Số liệu đầy đủ: [`docs/iot_results.json`](docs/iot_results.json).

## Mô hình

| Mã | Mô hình | File |
|---|---|---|
| B0 | TF-IDF + Logistic Regression (intent), CRF (slot) | `slu/models/classic.py` |
| B1 | BiLSTM + attention + CRF (Liu & Lane, 2016); B1+char thêm char-CNN | `slu/models/bilstm.py` |
| B2 | XLM-RoBERTa-base + CRF (kiểu JointBERT) | `slu/models/transformer.py` |
| B3 | PhoBERT-base + CRF | `slu/models/transformer.py` |
| – | Transformer encoder nhỏ, tự cài (2 lớp, 200 chiều, 4 head) + CRF, chỉ dùng cho ablation | `slu/models/small_transformer.py` |

- Lớp CRF tự cài đặt trong `slu/crf.py`.
- Loss chung có dạng `c · CE_intent + (1 − c) · NLL_CRF`.
- Kỹ thuật cải tiến nằm trong `slu/augment.py`, `slu/noise.py`, `slu/counterfactual.py`, gồm:
  - chèn nhiễu (`nodiac`, `telex`, `abbrev`);
  - thay giá trị slot theo (loại slot, intent);
  - che giá trị slot.

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Mô hình B2/B3 cần tải trọng số pretrained `FacebookAI/xlm-roberta-base` và `vinai/phobert-base` từ Hugging Face. Huấn luyện B2/B3 nên chạy trên GPU (nhóm dùng Kaggle). B0/B1 chạy được trên CPU.

## Dữ liệu (không có trong repo)

Repo **không chứa dữ liệu**. Cần tự tải và đặt dữ liệu theo cấu trúc sau:

```
data/
├── raw/vnslu/{train,dev,test}.jsonl      # VN-SLU: chỉ file nhãn, không cần audio
├── raw/phoatis/                          # PhoATIS syllable-level (chỉ để tái lập paper)
└── external/vilexnorm/                   # ViLexNorm (tập nhiễu theo mẫu người thật)
```

- **VN-SLU** (Tran và cộng sự, Interspeech 2024): https://github.com/tuyen-tran1/VN-SLU. Giấy phép chưa được công bố, nên nhóm chỉ dùng cho học tập, không phân phối lại dữ liệu hay trọng số đã huấn luyện. Xem [`data/README.md`](data/README.md) để biết SHA-256 và các vấn đề chất lượng đã phát hiện.
- **PhoATIS** (Dao và cộng sự, Interspeech 2021): https://github.com/VinAIResearch/JointIDSF. Chỉ dùng cho nghiên cứu và giáo dục, không phân phối lại.
- **ViLexNorm** (Nguyen và cộng sự, EACL 2024): giấy phép CC BY-NC-SA 4.0, chỉ dùng cho nghiên cứu.
- **Không dùng** bộ Hugging Face `linhqyy/soict_train`. Đây là tập con của VN-SLU với split bị trộn, nên sẽ rò rỉ test.

## Cách chạy

Mọi lệnh chạy từ thư mục gốc của repo.

```bash
# 1. Tiền xử lý: span trong ngoặc -> BIO mức âm tiết
python -I -X utf8 scripts/prepare_vnslu.py
python -I -X utf8 scripts/prepare_phoatis.py           # tùy chọn: tái lập PhoATIS

# 2. Sinh các tập đánh giá độ bền (nhiễu, value swap...), chỉ sinh một lần
python -I -X utf8 scripts/make_eval_sets.py --split dev
python -I -X utf8 scripts/make_eval_sets.py --split test   # chỉ sinh file, không chấm; make_vilex_sets.py cần cả hai
python -I -X utf8 scripts/make_vilex_sets.py
python -I -X utf8 scripts/normalize_baseline.py --split dev   # câu đã sửa trước, cho cách so sánh "sửa câu trước rồi mới hiểu"

# 3. Huấn luyện + đánh giá một cấu hình, một seed (seed 42/43/44)
python -I -X utf8 train.py --config configs/b1_bilstm_wd.yaml --seed 42 --no_test
python -I -X utf8 train.py --config configs/p04_r4.yaml --seed 42 --no_test        # mô hình cuối, cần GPU

# 4. Chấm một run trên toàn bộ các tập đánh giá
python -I -X utf8 scripts/eval_suite.py --run experiments/runs/<run_id>
python -I -X utf8 scripts/eval_suite.py --run experiments/runs/<run_id> --split dev_norm   # cần cho bước 5, chỉ với các mô hình gốc

# 5. So sánh có ý nghĩa thống kê (paired bootstrap 10.000 lần, hiệu chỉnh Holm)
python -I -X utf8 scripts/bootstrap_gd4.py

# 6. Ba ablation cuối trên CPU: huấn luyện 15 lượt rồi phân tích
bash scripts/run_cpu_ablation.sh
python -I -X utf8 scripts/ablation_analysis.py
python -I -X utf8 scripts/ablation_analysis.py --edge   # kiểm tra learning rate, cần thêm các run edge_* (mục 3 của docs/ablation_results.md)
python -I -X utf8 scripts/ablation_analysis.py --r4     # học chung và tách riêng trên XLM-R, cần các run p04_r4, abl_r4_* (GPU)

# 7. Phân tích lỗi trên dev
python -I -X utf8 scripts/error_analysis_dev.py
python -I -X utf8 scripts/train_dev_gap.py        # điểm khớp train so với dev, theo miền
python -I -X utf8 scripts/seed_vote_dev.py        # gộp 3 seed bằng bỏ phiếu

# 8. Tính khả thi cho IoT: nén mô hình, đo chi phí, tỉ lệ lệnh đúng (các bước ghi ở đầu file)
python -X utf8 scripts/iot_feasibility.py report

# Unit test (một test cần checkpoint, tự bỏ qua nếu máy không có)
python -m pytest tests
```

- Mỗi run ghi vào `experiments/runs/<run_id>/` các file `config.yaml`, `metrics.json`, `train_log.csv` và các file dự đoán. Kết quả của mọi run hoàn tất đều có trong `experiments/log.csv`.
- Bước 5 đến 8 cần thư mục run có file dự đoán hoặc checkpoint, và các file này không có trong repo. Đừng chạy bước 5 trên máy chưa có run: script sẽ ghi bảng rỗng đè lên kết quả trong `docs/`.
- Huấn luyện trên Kaggle GPU dùng hai script:
  - `kaggle/build_bundle.sh` đóng gói code và dữ liệu thành dataset **private**;
  - `kaggle/push_kernel.sh` đẩy notebook chạy danh sách job.
- Huấn luyện cả loạt BiLSTM và mô hình cổ điển trên CPU: `scripts/run_cpu_gd2_grid.sh`, `run_cpu_gd2_seeds.sh`, `run_cpu_gd3_bilstm.sh`, `run_cpu_gd4_bilstm.sh`.
- Các script đã dùng cho lần chấm test duy nhất: `scripts/run_gd4_fill_test.sh` và `scripts/score_gd4_test.py` (GĐ4); `kaggle/kernel/score_test.py` và `scripts/score_p07_test.py` (mô hình cuối).

## Kỷ luật đánh giá

- Mọi siêu tham số được chọn trên **dev**. Tập `select_mixed_0.3` chỉ dùng để chọn, không đưa vào báo cáo.
- **Test chỉ chấm một lần** cho mỗi cấu hình cuối. Với cấu hình thêm sau (R4), luật chọn và cách đọc kết quả được ghi lại trước khi chấm test.
- Mỗi cấu hình chạy 3 seed (42, 43, 44) và báo cáo mean ± std. So sánh giữa các cấu hình dùng paired bootstrap theo câu.

## Cấu trúc thư mục

```
├── train.py                  # huấn luyện + đánh giá một cấu hình, một seed
├── slu/                      # thư viện chính: dữ liệu, metric, CRF, mô hình, nhiễu, augmentation, optimizer, lệnh cho thiết bị
├── configs/                  # cấu hình YAML cho mọi thí nghiệm (b*, g4_*, p04_*, abl_*, edge_*, ...)
├── scripts/                  # tiền xử lý, sinh tập đánh giá, chấm suite, bootstrap, vẽ hình, phân tích
├── tests/                    # unit test (CRF, metric, nhiễu, augmentation, optimizer, lệnh cho thiết bị)
├── kaggle/                   # đóng gói dữ liệu private, kernel chạy GPU
├── experiments/              # log.csv + số liệu từng run, run Kaggle ở kaggle/*/unz/runs/ (không gồm model và file dự đoán)
├── docs/                     # kết quả từng giai đoạn, bảng, hình (docs/fig/)
└── data/README.md            # mô tả dữ liệu (bản thân dữ liệu không có trong repo)
```

## Tài liệu chính

| File | Nội dung |
|---|---|
| `data/README.md`, `docs/eda.md`, `docs/pilot.md` | Dữ liệu: chất lượng, quy tắc tiền xử lý, thống kê, thử nghiệm ban đầu |
| `docs/arch_figures.md`, `docs/viterbi_example.md` | Kiến trúc các mô hình; ví dụ tính CRF và Viterbi trên một câu thật |
| `docs/gd2_results.md` | Mô hình gốc và kiểm tra tái lập trên PhoATIS |
| `docs/training_dynamics.md`, `docs/p0b_results.md` | Phân tích quá trình huấn luyện: hội tụ, gradient, CRF, các sự cố |
| `docs/gd3_results.md` | Chẩn đoán: giá trị slot chưa gặp và văn bản nhiễu |
| `docs/gd4_results.md` | Hai kỹ thuật augmentation, ablation và kết quả test |
| `docs/p04_results.md`, `docs/p04_tables.md` | Thí nghiệm lịch learning rate và LR riêng cho CRF (mô hình cuối R4) |
| `docs/ablation_results.md`, `docs/ablation_cuoi.json` | Các ablation cuối: học chung, CRF, kiến trúc |
| `docs/iot_results.json` | Tính khả thi cho IoT: dung lượng, RAM, thời gian, tỉ lệ lệnh đúng, ngưỡng hỏi lại |
| `docs/phan_tich_loi_dev.md` | Phân tích lỗi trên dev, gồm cả mô hình cuối |

Trong các tài liệu này, "GĐ1" đến "GĐ5" là năm giai đoạn thực hiện; "P0-A", "P0-B", "P0-4", "P0-7" là các việc của GĐ5 (phân tích huấn luyện, đo đạc khi huấn luyện, lịch learning rate, chấm test mô hình cuối). "GĐ0a" trong code là bước kiểm tra dữ liệu ban đầu (`data/README.md`).

Vài file của GĐ5 trong `configs/` và `scripts/` được giữ nguyên như lúc chạy, nên phần đầu còn nhắc tới hai ghi chú lập trước thí nghiệm (`gd5_preregistration.md`, `spec_p04_lr_schedule.md`) không có trong repo. Luật chọn mô hình đặt trước nằm ở `docs/p04_results.md`.

## Tài liệu tham khảo dữ liệu và mô hình

- Tran et al. *VN-SLU: A Vietnamese Spoken Language Understanding Dataset.* Interspeech 2024.
- Dao et al. *Intent Detection and Slot Filling for Vietnamese.* Interspeech 2021 (PhoATIS, JointIDSF).
- Nguyen et al. *ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text.* EACL 2024.
- Conneau et al. *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020 (XLM-R).
- Nguyen & Nguyen. *PhoBERT: Pre-trained language models for Vietnamese.* Findings of EMNLP 2020.
- Liu & Lane. *Attention-Based Recurrent Neural Network Models for Joint Intent Detection and Slot Filling.* Interspeech 2016.
- Chen et al. *BERT for Joint Intent Classification and Slot Filling.* arXiv 2019 (JointBERT).
- Taillé et al. *Contextualized Embeddings in Named-Entity Recognition: An Empirical Study on Generalization.* ECIR 2020.

## Ghi chú

Code phục vụ mục đích học tập. Dữ liệu và trọng số mô hình không được phân phối, theo điều khoản của từng bộ dữ liệu ở trên.
