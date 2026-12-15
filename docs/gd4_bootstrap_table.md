| So sánh | metric | seed (A/B) | hiệu (A−B) | KTC 95% | p | ngưỡng Holm | kết luận |
|---|---|---|---|---|---|---|---|
| B: B2+B > B2, trộn 30% | slot_f1 | 3/3 | +24.41 | [+22.96, +25.82] | 0.0001 | 0.0056 | bác bỏ H0 |
| B: nhiễu thật 3x, B2+B > B2 | slot_f1 | 3/3 | +3.99 | [+3.26, +4.75] | 0.0001 | 0.0063 | bác bỏ H0 |
| B: B2+B > B2 sửa-trước, nhiễu thật 3x | slot_f1 | 3/3 | +3.11 | [+2.38, +3.84] | 0.0001 | 0.0071 | bác bỏ H0 |
| A: B2+A > B2, swap-unseen chuẩn hóa độ dài | cf_ln | 3/3 | +4.75 | [+3.62, +5.90] | 0.0001 | 0.0083 | bác bỏ H0 |
| A+B > B, swap-unseen (đóng góp của A) | cf_ln | 3/3 | +6.18 | [+4.97, +7.41] | 0.0001 | 0.0100 | bác bỏ H0 |
| A+B > A, trộn 30% (đóng góp của B) | slot_f1 | 3/3 | +25.85 | [+24.31, +27.32] | 0.0001 | 0.0125 | bác bỏ H0 |
| B3+B > B3, trộn 30% | slot_f1 | 3/3 | +20.60 | [+19.14, +22.06] | 0.0001 | 0.0167 | bác bỏ H0 |
| B1wd+B > B1wd, trộn 30% | slot_f1 | 3/3 | +4.68 | [+3.82, +5.54] | 0.0001 | 0.0250 | bác bỏ H0 |
| B1wd+B > B1wd sửa-trước, nhiễu thật 3x | slot_f1 | 3/3 | +0.83 | [+0.17, +1.48] | 0.0065 | 0.0500 | bác bỏ H0 |

Câu sạch (tiêu chí: cận dưới KTC 95% > −1 điểm):

| So sánh | seed (A/B) | hiệu (A−B) | KTC 95% | đạt tiêu chí |
|---|---|---|---|---|
| B2+B so với B2, câu sạch | 3/3 | +0.33 | [-0.16, +0.83] | đạt |
| B2+A so với B2, câu sạch | 3/3 | +0.42 | [-0.11, +0.95] | đạt |
| B2+A+B so với B2, câu sạch | 3/3 | +0.70 | [+0.11, +1.30] | đạt |
| B3+B so với B3, câu sạch | 3/3 | +0.67 | [+0.19, +1.17] | đạt |
| B1wd+B so với B1wd, câu sạch | 3/3 | +0.83 | [+0.32, +1.33] | đạt |
