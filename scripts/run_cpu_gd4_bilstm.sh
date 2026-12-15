#!/bin/bash
# GĐ4 – B1wd + B (noise q0.5), 3 seed song song trên CPU; sau đó chấm suite dev + lưu dự đoán test.
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
c=g4_b1wd_noise_q0.5
for s in 42 43 44; do
  python -I -X utf8 train.py --config configs/$c.yaml --seed $s --threads 2 > experiments/logs/${c}_s$s.log 2>&1 &
done
wait
for r in experiments/runs/${c}_s4*; do
  for sp in dev test; do python -I -X utf8 scripts/eval_suite.py --run "$r" --split $sp --threads 6 > "$r/suite_$sp.log" 2>&1 || echo "FAIL $r $sp"; done
  echo "done $r"
done
echo ALL_DONE
