# GĐ2: Kết quả baseline (cập nhật 08/12/2026, phần CPU)

- Toàn bộ số liệu đo trên **dev**. Test chưa được chấm (dự đoán đã lưu sẵn để chấm ở GĐ3).
- Mỗi ô ghi mean ± std qua 3 seed (42/43/44).
- B0 là mô hình tất định (TF-IDF + LR, CRF tối ưu bằng L-BFGS) nên chỉ chạy 1 lần.
- Tạo lại bảng: `python -I -X utf8 scripts/summarize_runs.py`

## 1. Chọn siêu tham số B1 (seed 42, chọn theo trung bình Intent Acc + Slot F1 trên dev)
| lr | hidden | mean(intent, slot) |
|---|---|---|
| 1e-3 | **128** | **90,12** ← chọn |
| 1e-3 | 256 | 90,07 |
| 5e-4 | 128 | 89,85 |
| 5e-4 | 256 | 89,44 |

B1+char dùng **đúng** cấu hình này. Chỉ khác B1 ở phần char-CNN, nên chênh lệch giữa hai mô hình là tác dụng riêng của char-CNN.

## 2. Dev sạch
| Mô hình | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | F1 câu chỉ có seen | F1 câu có unseen | Gap |
|---|---|---|---|---|---|---|---|---|---|
| B0 TF-IDF+CRF | 95,90 | 80,14 | 62,12 | 85,52 | 48,87 | 22,50 | 88,72 | 63,05 | 25,67 |
| B1 BiLSTM | 94,94 ± 0,08 | 85,68 ± 0,26 | 70,88 ± 0,25 | 90,75 ± 0,12 | 66,21 ± 1,51 | 45,00 ± 5,45 | 91,89 ± 0,19 | 73,74 ± 0,43 | 18,14 ± 0,25 |
| B1+char | 95,19 ± 0,39 | 86,36 ± 0,40 | 72,18 ± 0,78 | 91,38 ± 0,48 | 67,65 ± 2,38 | 45,83 ± 5,77 | 92,50 ± 0,13 | 74,56 ± 1,13 | 17,94 ± 1,09 |

Số mẫu ở dev: 2.154 slot seen, 442 partial, **80 new**. Nhóm new rất nhỏ nên recall dao động khoảng ±5 điểm giữa các seed.

> **[Cập nhật 09/12]** Số của B1 và B1+char ở bảng bỏ dấu dưới đây bị ảnh hưởng bởi lỗi vector `<unk>` (xem §5 mục 3). Bản sửa có word dropout đạt Slot F1 khoảng 25 khi bỏ dấu hoàn toàn, so với 7,7 của bản gốc. Xem `docs/gd3_results.md` §4.

## 3. Dev bỏ dấu (mô hình chỉ học trên dữ liệu sạch)
| Mô hình | Intent Acc | Slot F1 | Utt Acc |
|---|---|---|---|
| B0 | 35,76 | 22,60 | 3,39 |
| B1 | 14,06 ± 3,15 | 7,69 ± 0,70 | 0,90 ± 0,52 |
| B1+char | 13,00 ± 6,55 | 6,60 ± 1,29 | 0,82 ± 0,36 |

## 4. Slot F1 theo miền và theo số slot/câu
| Mô hình | Nhà thông minh | Trợ lý ảo | 1 slot | 2 slot | 3+ slot |
|---|---|---|---|---|---|
| B0 | 98,05 | 73,27 | 78,18 | 81,14 | 79,78 |
| B1 | 98,28 ± 0,29 | 81,03 ± 0,42 | 80,95 ± 0,77 | 87,74 ± 0,34 | 85,40 ± 0,57 |
| B1+char | 98,10 ± 0,33 | 82,03 ± 0,69 | 80,70 ± 1,15 | 88,48 ± 0,39 | 86,53 ± 0,24 |

## 5. Nhận xét [KC trên dev; phần diễn giải là ĐX]

1. **BiLSTM thu hẹp value shift so với CRF:**
   - Recall nhóm new tăng gấp đôi, từ 22,5 lên khoảng 45.
   - Khoảng chênh seen − unseen giảm từ 25,7 xuống khoảng 18 điểm.
   - Tuy vậy, khoảng chênh **vẫn còn 18 điểm**, nên trục A vẫn là vấn đề mở.
2. **Char-CNN chỉ giúp rất ít trên dữ liệu sạch:**
   - Slot F1 tăng khoảng +0,7 và Utt Acc khoảng +1,3. Mức tăng này chỉ cỡ 1–2 lần std, cần kiểm định thống kê trước khi kết luận.
   - Trên nhóm new thì char-CNN **không giúp được gì**.
3. **Mất dấu làm cả hai BiLSTM sụp đổ, nặng hơn cả CRF.** Đây là phát hiện quan trọng cho RQ1:
   - **[Sửa 09/12 sau khi rà soát]** Khi bỏ dấu, **52,3%** âm tiết dev thành OOV, không phải "gần như tất cả" như bản trước. 48% còn lại vẫn nằm trong vocab nhưng là **một từ khác** ("bàn" → "ban"), nên mô hình nhận vào tín hiệu sai chứ không chỉ thiếu tín hiệu.
   - **Có một yếu tố gây nhiễu (confound) do cài đặt [KC trong code]:** vocab lấy `min_freq=1` và không có word dropout. Vì vậy vector `<unk>` **không bao giờ được huấn luyện** và giữ nguyên giá trị khởi tạo ngẫu nhiên. Mọi từ OOV khi suy luận đều bị đưa vào một vector nhiễu.
     - OOV trên dev sạch chỉ 0,7%, nhưng trong slot nhóm new là **27,9%** (partial 2,9%, seen 0%). Vậy B1 bị thiệt ở chính nhóm new và ở tập bỏ dấu.
   - Char-CNN cũng không cứu được. Nhưng vì confound trên, **chưa đủ bằng chứng** để kết luận "mô hình không dùng kênh ký tự". Có thể là kênh ký tự có tín hiệu nhưng bị vector UNK ngẫu nhiên lấn át.
   - → Sẽ kiểm tra lại bằng biến thể B1/B1+char có **word dropout** (thay ngẫu nhiên âm tiết bằng `<unk>` với xác suất nhỏ khi huấn luyện, theo cách làm phổ biến của Lample et al. 2016 [Nhớ]). Đây vừa là cách sửa baseline cho công bằng, vừa là ứng viên cải tiến cho GĐ4.
4. **Shift theo miền lớn hơn shift theo cấu trúc câu:**
   - Miền nhà thông minh gần như đã giải xong (khoảng 98), toàn bộ phần khó nằm ở miền trợ lý ảo (73–82).
   - Câu có 3+ slot **không** khó hơn câu có 1 slot. Vậy giả thuyết "test khó vì câu có nhiều slot hơn" (nêu ở GĐ1) **không được dữ liệu dev ủng hộ**. Nguồn khó chính là miền và giá trị chưa gặp.

## 6. Reproduction check trên PhoATIS: Gate G2 ĐẠT (08/12/2026)

- Kaggle notebook private `ds201-gd2-repro-phoatis`, chạy trên GPU (log ghi `device cuda`).
- Cấu hình `configs/repro_phoatis_xlmr.yaml`: JointBERT+CRF XLM-R-base, 50 epoch, không dừng sớm, chọn checkpoint theo mean(intent, slot) trên dev.
- Mỗi seed mất khoảng 37 phút (44 giây/epoch). Checkpoint tốt nhất rơi vào epoch 12, 25 và 38 lần lượt ở seed 42, 43, 44.
- Kết quả gốc nằm ở `experiments/kaggle/ds201-gd2-repro-phoatis/`. Các dòng log đã được gộp vào `experiments/log.csv`.

| PhoATIS **test** | Intent Acc | Slot F1 | Sentence Acc |
|---|---|---|---|
| Paper: Dao et al. 2021, JointBERT+CRF XLM-R | 97,42 | 94,62 | 85,39 |
| Mình chạy (3 seed) | 97,31 ± 0,39 | 94,96 ± 0,19 | 85,52 ± 0,73 |
| Chênh lệch | −0,11 | +0,34 | +0,13 |

- Cả ba chỉ số đều nằm trong ngưỡng ±1 điểm, nên **pipeline của mình tái lập được paper** [KC].
- Khi so B2 và B3 trên VN-SLU, có thể coi khác biệt là do dữ liệu và mô hình, không phải do code đánh giá hay code huấn luyện.
- Trên dev PhoATIS, mô hình đạt 98,40 / 96,63 / 88,60.

Ghi chú:
- **[Rà soát 09/12]** "Utt Acc" của mình tính là intent đúng và mọi span đúng. Paper tính Sentence Acc bằng cách khớp **toàn bộ chuỗi nhãn**. Tính lại theo cách của paper được 84,77 / 86,00 / 85,55, trung bình 85,44, vẫn khớp với 85,39. Kết luận của Gate G2 không đổi.
- Paper báo cáo trung bình qua nhiều lần chạy với các seed khác nhau [KC 19/12: 5 seed, theo Dao và cs. 2021]. Mình chạy 3 seed, nên so sánh ở mức "nằm trong dao động" là hợp lý.
- PhoATIS gốc vốn có dấu. Khi bỏ dấu, Intent còn 69 và Slot F1 chỉ còn 8. Như vậy kể cả XLM-R dùng tokenizer subword cũng **sụp với văn bản không dấu** nếu chỉ học trên dữ liệu sạch. Đây là thêm một bằng chứng cho trục B: kiến trúc mạnh hơn thôi chưa giải quyết được vấn đề.

## 7. B2 (XLM-R) và B3 (PhoBERT) trên VN-SLU, dev (08/12/2026)

Kaggle GPU, `patience: 10` (B1 giữ 5), 3 seed. Dev, mean ± std. Nguồn: `experiments/kaggle/ds201-gd2-b{2-xlmr,3-phobert}/`.

| Mô hình | Intent Acc | Slot F1 | Utt Acc | Recall seen | Recall partial | Recall new | Gap |
|---|---|---|---|---|---|---|---|
| B0 | 95,90 | 80,14 | 62,12 | 85,52 | 48,87 | 22,50 | 25,67 |
| B1 | 94,94 ± 0,08 | 85,68 ± 0,26 | 70,88 ± 0,25 | 90,75 | 66,21 | 45,00 ± 5,45 | 18,14 ± 0,25 |
| B1+char | 95,19 ± 0,39 | 86,36 ± 0,40 | 72,18 ± 0,78 | 91,38 | 67,65 | 45,83 ± 5,77 | 17,94 ± 1,09 |
| **B2 XLM-R** | 96,21 ± 0,04 | **88,76 ± 0,22** | **76,44 ± 0,36** | **93,48 ± 0,33** | 74,59 ± 0,65 | 60,00 ± 6,61 | 14,63 ± 0,69 |
| **B3 PhoBERT** | **96,84 ± 0,27** | 87,40 ± 0,11 | 73,66 ± 0,36 | 90,59 ± 0,33 | 74,51 ± 0,52 | **66,25 ± 3,75** | **12,60 ± 0,52** |

Dev bỏ dấu (mô hình học trên dữ liệu sạch): B2 Intent 30,2 / Slot 13,6; B3 25,4 / 12,4. Vẫn sụp, chỉ hơn B1 một chút.

Slot F1 theo miền: nhà thông minh B2 98,7 / B3 97,6; trợ lý ảo B2 85,1 / B3 83,7.

Huấn luyện: B2 dừng sớm ở 18–36 epoch (best epoch 26, 9, 8); B3 dừng ở 22–30 epoch (best epoch 20, 20, 12). Mỗi seed mất 28–63 phút trên GPU.

**Nhận xét [KC trên dev; diễn giải là ĐX]**
1. **Thứ tự theo Slot F1:** B2 > B3 > B1+char > B1 > B0. Khoảng cách B2 so với B1+char là khoảng +2,4 điểm, lớn hơn nhiều std, nên đủ chắc để nói B2 tốt hơn. Chưa có kiểm định bootstrap (làm ở GĐ3).
2. **Hai Transformer đánh đổi nhau:**
   - B2 hơn ở Slot F1 và nhóm giá trị đã gặp (93,5 so với 90,6).
   - B3 hơn ở Intent Acc (96,8 so với 96,2), ở nhóm new (66,3 so với 60,0) và có gap nhỏ nhất (12,6).
   - Phần B3 hơn ở nhóm new có std lớn (nhóm new chỉ có 80 mẫu), nên đừng kết luận mạnh.
3. **B3 bị trần do tách từ:** khi tách bằng underthesea, trần Slot F1 cấp âm tiết trên dev là 97,9, vì ranh giới từ cắt ngang span ở ~~khoảng 137/1.415 câu~~ **65/1.415 câu** [đính chính 12/12, `scripts/arch_figures.py`: con số 137 thực ra là số câu *fallback*, tức underthesea tách lệch âm tiết, vd. “77%” → “77 %”, nên code giữ nguyên âm tiết và B3 nhận cả câu không tách từ. Trần 97,9 không đổi]. Có thể giải thích một phần việc B3 thua B2 ở nhóm seen. Chưa kiểm chứng bằng thực nghiệm.
4. **Value shift vẫn còn ở mô hình mạnh nhất:** gap còn 12,6–14,6 điểm. Recall nhóm new là 60–66, nên trục A vẫn là vấn đề mở ngay cả khi dùng pretrained.
5. **Pretrained không cứu được nhiễu mất dấu.** Cả XLM-R lẫn PhoBERT đều sụp, nên "đổi sang kiến trúc mạnh hơn" không giải quyết trục B. Kết quả này cùng chiều với reproduction trên PhoATIS (§6).
6. **Khác biệt về cấu hình khi so sánh:** B2/B3 dùng patience 10, B1 dùng patience 5. Chênh lệch lớn nên không ảnh hưởng thứ tự, nhưng khi viết báo cáo phải ghi rõ.

## 8. Còn chờ
- Chấm test và chẩn đoán sâu: GĐ3 (`docs/gd3_spec.md`, kết quả ở `docs/gd3_results.md`).
- B3: kể cả khi đoán đúng 100% ở mức từ, Slot F1 trên dev sau khi chuyển về mức âm tiết cũng chỉ đạt tối đa **97,9**, vì ranh giới từ cắt ngang span. Con số này sẽ được ghi cạnh kết quả của B3.
