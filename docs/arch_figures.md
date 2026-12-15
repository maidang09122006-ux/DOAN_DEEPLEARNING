# Hình kiến trúc K1–K3 (P0-A2)

Sinh bởi `scripts/arch_figures.py`. Không đọc file test. Hình ở `docs/fig/arch/`.

Câu ví dụ (dev, id `6484941519e040a5ba5e4b5e`): “kiểm tra đèn tròn trong nhà giữ đồ”, intent “kiểm tra tình trạng thiết bị”.

## Số liệu dùng trên hình [KC]

| Mục | Giá trị | Nguồn |
|---|---|---|
| B1wd: vocab âm tiết, emb, hidden/hướng, số lớp | 1.822, 200, 128, 2 | checkpoint + config seed 42 |
| Số intent / số nhãn IOB2 | 29 / 109 | `Labels(train)` = `labels.json` |
| B1wd: α_t trên câu ví dụ | kiểm 0,12, tra 0,53, đèn 0,29, tròn 0,05, trong 0,01, nhà <0,01, giữ 0,01, đồ <0,01 | forward thật, eval mode |
| B1wd: xác suất intent dự đoán | 1,000 | như trên |
| B2: vocab, vị trí tối đa, số lớp, d, FFN | 250.002, 514, 12, 768, 3.072 | shape checkpoint |
| B3: vocab, vị trí tối đa, số lớp, d, FFN | 64.001, 258, 12, 768, 3.072 | shape checkpoint |
| Tham số B1wd / B1c-wd / B2 / B3 | 1.211.197 / 1.275.647 / 278.161.869 / 135.116.493 | đếm trên checkpoint |
| Encoder Transformer, mỗi lớp: Q/K/V/O, FFN, 2 LayerNorm | 2.362.368 + 4.722.432 + 3.072 = 7.087.872 | công thức = checkpoint |
| 12 lớp + pooler | 85.054.464 + 590.592 = 85.645.056 | như trên |
| Embedding B2 / B3 (riêng bảng token) | 192.398.592 (192.001.536) / 49.353.216 (49.152.768) | như trên |
| Tỉ lệ embedding / tổng: B2 / B3 | 69,2% / 36,5% | như trên |
| Tách từ câu ví dụ (underthesea) | kiểm_tra / đèn_tròn / trong / nhà / giữ / đồ | `underthesea` 9.5.0 |
| Ví dụ span bị cắt ngang (id `648ddc4a4c840268fb3e3223`) | làm / ơn / hãy / đóng_cửa / ngoài / cổng / lại; gold O O O O B-device O B-living_space O; sau khi qua mức từ: O O O O O O B-living_space O | như trên |
| B3 trên dev: câu fallback (tách lệch âm tiết) | 137/1.415 | như trên |
| B3 trên dev: âm tiết / từ | 1,12 | như trên |
| B3: trần Slot F1 dev do tách từ, số câu bị cắt ngang span | 97,9, 65 | như trên |

**Đính chính `gd2_results.md` §7 mục 3:** trần 97,9 đúng, nhưng 137/1.415 là số câu *fallback* (underthesea tách lệch âm tiết), không phải số câu bị cắt ngang span (65).

Ranh giới subword trên K3 là **sơ đồ** (máy không có tokenizer XLM-R/PhoBERT); hình ghi rõ điều này.

## Kiểm tra

| Kiểm tra | Tính được | Mong đợi | Đạt |
|---|---|---|---|
| B1wd: embedding = vocab × emb | 364400 | 364400 | ✓ |
| B1wd: BiLSTM = công thức LSTM 2 lớp 2 hướng | 733184 | 733184 | ✓ |
| B1wd: attention + 2 head + CRF = công thức | 113613 | 113613 | ✓ |
| B1c-wd: BiLSTM + char-CNN = công thức (char 50, 50 bộ lọc, k 3) | 797634 | 797634 | ✓ |
| B1wd: labels.json của run = Labels(train) | True | True | ✓ |
| B1wd: forward lại câu ví dụ = pred_dev.jsonl (intent) | kiểm tra tình trạng thiết bị | kiểm tra tình trạng thiết bị | ✓ |
| B1wd: forward lại câu ví dụ = pred_dev.jsonl (tag) | ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space'] | ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space'] | ✓ |
| B1wd: Σ α_t = 1 | 1.0 | 1.0 | ✓ |
| B1wd: câu ví dụ không có âm tiết <unk> | 0 | 0 | ✓ |
| B2: head + CRF = công thức | 118221 | 118221 | ✓ |
| B2: số intent / nhãn = B1 | (29, 109) | (29, 109) | ✓ |
| B2: pred_dev câu ví dụ = gold | ('kiểm tra tình trạng thiết bị', ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space']) | ('kiểm tra tình trạng thiết bị', ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space']) | ✓ |
| B3: head + CRF = công thức | 118221 | 118221 | ✓ |
| B3: số intent / nhãn = B1 | (29, 109) | (29, 109) | ✓ |
| B3: pred_dev câu ví dụ = gold | ('kiểm tra tình trạng thiết bị', ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space']) | ('kiểm tra tình trạng thiết bị', ['O', 'O', 'B-device', 'I-device', 'O', 'B-living_space', 'I-living_space', 'I-living_space']) | ✓ |
| B2/B3: cùng số lớp, d, FFN, số tham số encoder | (12, 768, 3072, 85645056) | (12, 768, 3072, 85645056) | ✓ |
| B3 dùng tách từ, B2 không | (True, False) | (True, False) | ✓ |
| B2: embedding = V·d + P·d + d + 2d | 192398592 | 192398592 | ✓ |
| B2: encoder = 12 × (QKVO + FFN + 2 LN) + pooler | 85645056 | 85645056 | ✓ |
| B3: embedding = V·d + P·d + d + 2d | 49353216 | 49353216 | ✓ |
| B3: encoder = 12 × (QKVO + FFN + 2 LN) + pooler | 85645056 | 85645056 | ✓ |
| Câu ví dụ: underthesea không fallback | False | False | ✓ |
| Câu cắt ngang span: có từ 'đóng_cửa', trải ngược làm mất span device | (True, False) | (True, False) | ✓ |
| B3: trần Slot F1 dev do tách từ (gd2_results) | 97.9 | 97.9 | ✓ |
| B3: số câu dev fallback (= con số 137 của gd2_results) | 137 | 137 | ✓ |
| B3: câu có span bị cắt ngang = câu mất span khi trải về âm tiết | 65 | 65 | ✓ |

**26/26 kiểm tra đạt.**
