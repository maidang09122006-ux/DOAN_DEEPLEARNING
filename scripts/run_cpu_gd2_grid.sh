#!/bin/bash
# GĐ2 – chạy trên CPU: B0 (1 lần, tất định) + lưới B1 (4 cấu hình, seed 42), song song.
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
python -I -X utf8 train.py --config configs/b0_classic.yaml --seed 42 > experiments/logs/b0_s42.log 2>&1 &
for c in configs/grid/b1_*.yaml; do
  n=$(basename $c .yaml)
  python -I -X utf8 train.py --config $c --seed 42 --threads 4 > experiments/logs/${n}_s42.log 2>&1 &
done
wait
echo ALL_DONE
