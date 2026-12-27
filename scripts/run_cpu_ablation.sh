#!/bin/bash
# Ba ablation cuối (docs/spec_ablation_cuoi.md): 13 lượt, rồi 2 seed còn lại cho Transformer nhỏ thắng lưới.
# Chạy trên CPU, 5 lượt song song, mỗi lượt 2 luồng (như các run B1 trước). Không dự đoán test.
cd "$(dirname "$0")/.."
mkdir -p experiments/logs
export P=${P:-5}

run() {   # $1 = config, $2 = seed; bỏ qua nếu đã có run hoàn chỉnh, nên có thể gọi lại script khi bị ngắt
  if ls experiments/runs/"$1"_s"$2"_*/model.pt > /dev/null 2>&1; then echo "SKIP $1 s$2"; return; fi
  python -I -X utf8 train.py --config "configs/$1.yaml" --seed "$2" --threads 2 --no_test > "experiments/logs/$1_s$2.log" 2>&1 \
    && echo "OK $1 s$2 $(date +%H:%M)" || echo "FAIL $1 s$2"
}
export -f run

{
  for s in 42 43 44; do for c in abl_b1wd_intent_only abl_b1wd_slot_only; do echo "$c $s"; done; done
  for s in 42 43 44; do echo "abl_b1wd_nocrf $s"; done
  for c in abl_tf_lr0.001_l2 abl_tf_lr0.0003_l2 abl_tf_lr0.001_l4 abl_tf_lr0.0003_l4; do echo "$c 42"; done
} | xargs -P "$P" -L 1 bash -c 'run "$0" "$1"'

best=$(python -I -X utf8 scripts/ablation_analysis.py --pick_grid) || { echo "FAIL chọn lưới"; exit 1; }
echo "GRID_BEST $best"
printf '%s 43\n%s 44\n' "$best" "$best" | xargs -P 2 -L 1 bash -c 'run "$0" "$1"'
echo ALL_DONE
