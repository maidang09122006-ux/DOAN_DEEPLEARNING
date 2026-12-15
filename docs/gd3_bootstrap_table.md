| A | B | metric | #câu | hiệu (A−B) | KTC 95% | p một phía | có ý nghĩa |
|---|---|---|---|---|---|---|---|
| b1c_bilstm_char:orig | b1_bilstm:orig | slot_f1 | 1415 | +0.68 | [+0.13, +1.23] | 0.0071 | có |
| b2_xlmr:orig | b3_phobert:orig | slot_f1 | 1415 | +1.37 | [+0.55, +2.21] | 0.0001 | có |
| b2_xlmr:orig | b1c_bilstm_char:orig | slot_f1 | 1415 | +2.41 | [+1.65, +3.16] | 0.0000 | có |
| b3_phobert:orig | b2_xlmr:orig | intent_acc | 1415 | +0.66 | [+0.21, +1.11] | 0.0023 | có |
| b1_bilstm_wd:orig | b1_bilstm_p10:orig | slot_f1 | 1415 | +0.43 | [-0.14, +1.00] | 0.0690 | không |
| b1c_bilstm_char_wd:orig | b1_bilstm_wd:orig | slot_f1 | 1415 | +0.37 | [-0.19, +0.92] | 0.0962 | không |
| b1_bilstm_wd:nodiac_0.3 | b1_bilstm_p10:nodiac_0.3 | slot_f1 | 1415 | +15.30 | [+14.07, +16.52] | 0.0000 | có |
| b1c_bilstm_char_wd:nodiac_0.3 | b1_bilstm_wd:nodiac_0.3 | slot_f1 | 1415 | -4.54 | [-5.52, -3.56] | 0.0000 | có |
| b0_classic:swap_seen | b0_classic:swap_unseen | cf_recall | 1315 | +22.11 | [+19.95, +24.26] | 0.0000 | có |
| b1_bilstm:swap_seen | b1_bilstm:swap_unseen | cf_recall | 1315 | +13.77 | [+12.20, +15.40] | 0.0000 | có |
| b1c_bilstm_char:swap_seen | b1c_bilstm_char:swap_unseen | cf_recall | 1315 | +14.05 | [+12.42, +15.73] | 0.0000 | có |
| b1_bilstm_wd:swap_seen | b1_bilstm_wd:swap_unseen | cf_recall | 1315 | +15.70 | [+14.03, +17.41] | 0.0000 | có |
| b1c_bilstm_char_wd:swap_seen | b1c_bilstm_char_wd:swap_unseen | cf_recall | 1315 | +15.53 | [+13.85, +17.25] | 0.0000 | có |
| b2_xlmr:swap_seen | b2_xlmr:swap_unseen | cf_recall | 1315 | +9.41 | [+7.86, +10.96] | 0.0000 | có |
| b3_phobert:swap_seen | b3_phobert:swap_unseen | cf_recall | 1315 | +8.21 | [+6.52, +9.90] | 0.0000 | có |
