| So sánh | metric | seed (A/B) | hiệu (A−B) | KTC 95% | p | ngưỡng Holm | kết luận |
|---|---|---|---|---|---|---|---|
| B: B2+B > B2, trộn 30% | slot_f1 | 3/3 | +20.94 | [+19.88, +22.00] | 0.0001 | 0.0056 | bác bỏ H0 |
| B: nhiễu thật 3x, B2+B > B2 | slot_f1 | 3/3 | +3.99 | [+3.41, +4.58] | 0.0001 | 0.0063 | bác bỏ H0 |
| B: B2+B > B2 sửa-trước, nhiễu thật 3x | slot_f1 | 3/3 | +2.53 | [+1.98, +3.08] | 0.0001 | 0.0071 | bác bỏ H0 |
| A: B2+A > B2, swap-unseen chuẩn hóa độ dài | cf_ln | 3/3 | +5.57 | [+4.74, +6.40] | 0.0001 | 0.0083 | bác bỏ H0 |
| A+B > B, swap-unseen (đóng góp của A) | cf_ln | 3/3 | +6.94 | [+6.11, +7.77] | 0.0001 | 0.0100 | bác bỏ H0 |
| A+B > A, trộn 30% (đóng góp của B) | slot_f1 | 3/3 | +21.94 | [+20.88, +23.00] | 0.0001 | 0.0125 | bác bỏ H0 |
| B3+B > B3, trộn 30% | slot_f1 | 3/3 | +18.48 | [+17.45, +19.51] | 0.0001 | 0.0167 | bác bỏ H0 |
| B1wd+B > B1wd, trộn 30% | slot_f1 | 3/3 | +4.00 | [+3.36, +4.65] | 0.0001 | 0.0250 | bác bỏ H0 |
| B1wd+B > B1wd sửa-trước, nhiễu thật 3x | slot_f1 | 3/3 | +0.11 | [-0.46, +0.69] | 0.3513 | 0.0500 | không bác bỏ |

Câu sạch (tiêu chí: cận dưới KTC 95% > −1 điểm):

| So sánh | seed (A/B) | hiệu (A−B) | KTC 95% | đạt tiêu chí |
|---|---|---|---|---|
| B2+B so với B2, câu sạch | 3/3 | +0.19 | [-0.28, +0.67] | đạt |
| B2+A so với B2, câu sạch | 3/3 | +1.13 | [+0.61, +1.64] | đạt |
| B2+A+B so với B2, câu sạch | 3/3 | +1.50 | [+0.97, +2.03] | đạt |
| B3+B so với B3, câu sạch | 3/3 | +0.87 | [+0.42, +1.31] | đạt |
| B1wd+B so với B1wd, câu sạch | 3/3 | +0.56 | [+0.11, +1.00] | đạt |
