# P0-7: chấm test R4 (một lần, theo preregistration mục 2)

Slot F1 trên TEST (trung bình ± độ lệch chuẩn qua 3 seed), trừ cột Intent và Utt.

| Recipe | Intent (sạch) | Slot F1 sạch | Utt Acc | mixed_0.3 | nodiac_1.0 | telex_0.3 | abbrev_0.3 | vilex_1x | vilex_3x | swap-unseen (recall) | swap-unseen (chuẩn hóa độ dài) | I- sai luật (orig, 3 seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 (B2 + A + B) | 96,15 ± 0,21 | 83,33 ± 0,11 | 66,39 ± 0,15 | 81,83 ± 0,17 | 75,33 ± 1,48 | 81,69 ± 0,54 | 83,23 ± 0,20 | 82,73 ± 0,09 | 81,33 ± 0,35 | 79,20 ± 0,72 | 77,32 ± 0,91 | 299 / 19810 |
| R4 (B2 + A + B, LR CRF 1e-3) | 96,21 ± 0,17 | 83,46 ± 0,29 | 66,17 ± 0,36 | 81,49 ± 0,88 | 73,06 ± 2,69 | 81,20 ± 1,05 | 83,32 ± 0,30 | 82,68 ± 0,19 | 81,28 ± 0,12 | 78,75 ± 1,41 | 76,55 ± 1,74 | 46 / 19943 |

Bootstrap ghép câu, Slot F1, R4 − R0 (B = 10.000, seed 2024). Chỉ báo cáo, không dùng để chọn.

| Tập | Δ (điểm) | KTC 95% |
|---|---|---|
| orig | +0,13 | [-0,29; 0,54] |
| mixed_0,3 | -0,33 | [-0,81; 0,15] |
| vilex_1x | -0,05 | [-0,47; 0,37] |
