# Hiểu câu lệnh tiếng Việt: Intent Detection + Slot Filling và độ bền của mô hình

Đồ án môn **DS201 – Deep Learning trong Khoa học Dữ liệu**, Trường ĐH Công nghệ Thông tin (UIT – ĐHQG-HCM).

Bài toán **Spoken Language Understanding (SLU)** trên văn bản tiếng Việt: với mỗi câu lệnh (nhà thông minh, trợ lý ảo), mô hình làm **cùng lúc** hai việc:

- **Intent detection**: phân loại ý định của cả câu (28 intent).
- **Slot filling**: gán nhãn BIO cho từng âm tiết (54 loại slot).

Ví dụ: *"bật đèn phòng khách lúc 7 giờ tối"*. Intent là `bật thiết bị`. Slot: `đèn` là `device`, `phòng khách` là `living_space`, `7 giờ tối` là `time_at`.

Trọng tâm của đồ án là **độ bền (robustness)** dưới dịch chuyển phân phối, theo hai trục:

- **Trục A, value shift:** mô hình có nhận ra giá trị slot chưa từng gặp khi huấn luyện không?
- **Trục B, văn bản nhiễu:** mô hình có chịu được câu mất dấu, gõ Telex, viết tắt, hay nhiễu theo mẫu người thật (ViLexNorm) không?

## Kết quả chính

Đây là số liệu trên tập test VN-SLU, Slot F1, trung bình ± độ lệch chuẩn của 3 seed. Test chỉ được chấm **một lần**, sau khi đã khóa cấu hình trên dev.

| Cấu hình | Sạch | Nhiễu trộn 30% | Bỏ dấu 100% | ViLexNorm 3x | Recall giá trị lạ* |
|---|---|---|---|---|---|
| XLM-R + CRF (B2 gốc) | 81,8 ± 0,4 | 59,4 ± 1,5 | 14,7 ± 0,5 | 76,5 ± 1,3 | 70,2 ± 1,0 |
| B2 + huấn luyện chống nhiễu (B) | 82,0 ± 0,3 | 80,3 ± 0,9 | 71,8 ± 2,5 | 80,5 ± 0,3 | 70,4 ± 0,7 |
| B2 + thay giá trị slot (A) | 83,0 ± 0,4 | 59,9 ± 0,8 | 13,0 ± 1,5 | 77,1 ± 1,5 | 75,8 ± 1,3 |
| **B2 + A + B** | **83,3 ± 0,1** | **81,8 ± 0,2** | 75,3 ± 1,5 | **81,3 ± 0,3** | **77,3 ± 0,9** |
| PhoBERT + CRF (B3 gốc) | 81,2 ± 0,3 | 59,4 ± 1,1 | 13,7 ± 1,3 | 74,2 ± 0,4 | 70,5 ± 0,6 |
| BiLSTM + attention + CRF (B1) | 79,6 ± 0,3 | 70,3 ± 0,7 | 25,1 ± 0,7 | 75,0 ± 0,5 | 59,3 ± 0,4 |

\* Recall trên các span được thay bằng giá trị chưa gặp, đã chuẩn hóa theo độ dài span.

Ba điểm rút ra:

1. Mô hình **thuộc lòng giá trị slot**. Gặp giá trị lạ, recall tụt khoảng 8–9 điểm ở Transformer, 14–16 điểm ở BiLSTM và 22 điểm ở CRF.
2. Mô hình pretrained **rất mong manh với văn bản bẩn**. Chèn nhiễu khi huấn luyện đưa XLM-R từ 59,4 lên 80,3 ở nhiễu trộn 30%. Trên nhiễu theo mẫu người thật, cách này hơn hướng "sửa câu trước rồi mới hiểu" khoảng 2,5 điểm (bootstrap, có ý nghĩa thống kê).
3. Hai kỹ thuật **bổ trợ nhau**: ghép lại cho mô hình tốt nhất ở gần như mọi tập.

Chi tiết xem [`docs/bao_cao_tong_hop.md`](docs/bao_cao_tong_hop.md) và [`docs/gd4_results.md`](docs/gd4_results.md).

## Mô hình

| Mã | Mô hình | File |
|---|---|---|
| B0 | TF-IDF + Logistic Regression (intent), CRF (slot) | `slu/models/classic.py` |
| B1 | BiLSTM + attention + CRF (Liu & Lane, 2016); B1+char thêm char-CNN | `slu/models/bilstm.py` |
| B2 | XLM-RoBERTa-base + CRF (kiểu JointBERT) | `slu/models/transformer.py` |
| B3 | PhoBERT-base + CRF | `slu/models/transformer.py` |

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

Repo **không chứa dữ liệu**. Bạn cần tự tải và đặt dữ liệu theo cấu trúc sau:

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
python -I -X utf8 scripts/make_vilex_sets.py

# 3. Huấn luyện + đánh giá một cấu hình, một seed (seed 42/43/44)
python -I -X utf8 train.py --config configs/b1_bilstm_wd.yaml --seed 42 --no_test
python -I -X utf8 train.py --config configs/g4_b2_sub0.5_noise0.5.yaml --seed 42 --no_test

# 4. Chấm một run trên toàn bộ các tập đánh giá
python -I -X utf8 scripts/eval_suite.py --run experiments/runs/<run_id>

# 5. So sánh có ý nghĩa thống kê (paired bootstrap 10.000 lần, hiệu chỉnh Holm)
python -I -X utf8 scripts/bootstrap_gd4.py

# Unit test
python -m pytest tests
```

- Mỗi run ghi vào `experiments/runs/<run_id>/` các file `config.yaml`, `metrics.json`, `train_log.csv` và các file dự đoán. Mọi run đều được ghi thêm một dòng vào `experiments/log.csv`.
- Huấn luyện trên Kaggle GPU dùng hai script:
  - `kaggle/build_bundle.sh` đóng gói code và dữ liệu thành dataset **private**;
  - `kaggle/push_kernel.sh` đẩy notebook chạy danh sách job.

## Kỷ luật đánh giá

- Mọi siêu tham số được chọn trên **dev**. Tập `select_mixed_0.3` chỉ dùng để chọn, không đưa vào báo cáo.
- **Test chỉ chấm một lần** cho mỗi cấu hình cuối. Cấu hình mới phải được đăng ký trước trong [`docs/gd5_preregistration.md`](docs/gd5_preregistration.md) rồi mới được chấm test.
- Mỗi cấu hình chạy 3 seed (42, 43, 44) và báo cáo mean ± std. So sánh giữa các cấu hình dùng paired bootstrap theo câu.

## Cấu trúc thư mục

```
├── train.py                  # huấn luyện + đánh giá một cấu hình, một seed
├── slu/                      # thư viện chính: dữ liệu, metric, CRF, mô hình, nhiễu, augmentation, optimizer
├── configs/                  # cấu hình YAML cho mọi thí nghiệm (b*, g4_*, p04_*, ...)
├── scripts/                  # tiền xử lý, sinh tập đánh giá, chấm suite, bootstrap, vẽ hình, phân tích
├── tests/                    # unit test (CRF, metric, nhiễu, augmentation, optimizer)
├── kaggle/                   # đóng gói dữ liệu private, kernel chạy GPU
├── experiments/              # log.csv + số liệu từng run (không gồm model và file dự đoán)
├── docs/                     # spec từng giai đoạn, kết quả, bảng, hình (docs/fig/)
└── data/README.md            # mô tả dữ liệu (bản thân dữ liệu không có trong repo)
```

## Tài liệu chính

| File | Nội dung |
|---|---|
| `docs/bao_cao_tong_hop.md` | Báo cáo tổng hợp toàn đồ án |
| `docs/chuong2_mo_hinh.md` | Chương mô hình: kiến trúc và quá trình huấn luyện |
| `docs/gd{1..4}_spec.md`, `docs/gd{2..4}_results.md` | Đặc tả và kết quả từng giai đoạn |
| `docs/training_dynamics.md`, `docs/p0b_results.md` | Phân tích quá trình huấn luyện |
| `docs/spec_p04_lr_schedule.md`, `docs/p04_tables.md` | Thí nghiệm lịch learning rate và LR riêng cho CRF |
| `docs/gd5_preregistration.md` | Đăng ký trước luật chọn cấu hình |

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
