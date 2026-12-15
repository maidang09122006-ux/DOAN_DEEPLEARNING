#!/bin/bash
# GĐ3 – B1/B1+char có word dropout (sửa lỗi <unk>) + đối chứng B1 patience 10, 3 seed, song song trên CPU.
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
for c in b1_bilstm_wd b1c_bilstm_char_wd b1_bilstm_p10; do for s in 42 43 44; do
  python -I -X utf8 train.py --config configs/$c.yaml --seed $s --threads 2 > experiments/logs/${c}_s$s.log 2>&1 &
done; done
wait
echo ALL_DONE
