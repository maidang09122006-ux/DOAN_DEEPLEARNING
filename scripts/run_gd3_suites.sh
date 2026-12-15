#!/bin/bash
# GĐ3: chạy eval_suite cho mọi run baseline (bỏ qua run đã có suite.json). 3 tiến trình song song.
cd "$(dirname "$0")/.."
ls -d experiments/runs/b0_classic_s42_* experiments/runs/b1*_s4[234]_* experiments/kaggle/ds201-gd2-b*/unz/runs/* 2>/dev/null \
  | grep -v "lr0\|smoke" | while read r; do [ -f "$r/suite.json" ] || echo "$r"; done \
  | xargs -P 3 -I{} sh -c 'python -I -X utf8 scripts/eval_suite.py --run "{}" --threads 6 > "{}/suite.log" 2>&1; tail -1 "{}/suite.log"'
echo ALL_DONE
