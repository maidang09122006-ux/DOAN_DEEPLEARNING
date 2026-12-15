#!/bin/bash
# Bổ sung dự đoán TEST còn thiếu (chỉ lưu dự đoán, KHÔNG chấm): tập vilex_* cho 11 run, test_norm (sửa-trước) cho B2/B3/B1wd gốc.
cd "$(dirname "$0")/.."
VIL="b2_xlmr_s4 b3_phobert_s4 b1_bilstm_wd_s4 g4_b2_noise_q0.5_s42 g4_b2_sub_p0.5_s42"
NORM="b2_xlmr_s4 b3_phobert_s4 b1_bilstm_wd_s4"
runs() { ls -d experiments/runs/$1*/ experiments/kaggle/*/unz/runs/$1*/ 2>/dev/null; }
{ for p in $VIL; do for r in $(runs $p); do echo "test|vilex_|$r"; done; done
  for p in $NORM; do for r in $(runs $p); do echo "test_norm|orig,mixed_0.3,nodiac_1.0,telex_0.3,abbrev_0.3,vilex_|$r"; done; done; } |
xargs -P 2 -I{} bash -c 'IFS="|" read sp only r <<< "{}"; python -I -X utf8 scripts/eval_suite.py --run "$r" --split $sp --only "$only" --threads 4 > "$r/fill_${sp}.log" 2>&1 && echo "ok $sp $r" || echo "FAIL $sp $r"'
echo ALL_DONE
