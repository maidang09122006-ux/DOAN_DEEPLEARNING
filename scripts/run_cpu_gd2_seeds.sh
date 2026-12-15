#!/bin/bash
# GĐ2 – B1 và B1+char với cấu hình đã chọn, 3 seed, song song trên CPU.
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
for c in b1_bilstm b1c_bilstm_char; do for s in 42 43 44; do
  python -I -X utf8 train.py --config configs/$c.yaml --seed $s --threads 3 > experiments/logs/${c}_s$s.log 2>&1 &
done; done
wait
echo ALL_DONE
