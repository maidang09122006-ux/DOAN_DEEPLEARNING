#!/bin/bash
# Đẩy 1 kernel GPU chạy danh sách job. Dùng:
#   bash kaggle/push_kernel.sh <username> <kernel-slug> "configs/repro_phoatis_xlmr.yaml:42 configs/repro_phoatis_xlmr.yaml:43"
# Kéo kết quả: kaggle kernels output <username>/<kernel-slug> -p experiments/kaggle/<kernel-slug>
# Tham số 4 (P0-B): các split cho eval_suite, mặc định "dev". "dev test" CHỈ dùng cho lần chấm test duy nhất (P0-7).
set -e
cd "$(dirname "$0")/.."
U=$1; K=$2; JOBS=$3; SPLITS=${4:-dev}
case " $SPLITS " in *" test "*) echo "CẢNH BÁO: kernel sẽ dự đoán test. Chỉ dùng cho lần chấm test duy nhất, sau khi đã khóa cấu hình." >&2;; esac
D=kaggle/kernel_build/$K; rm -rf $D; mkdir -p $D
{ echo "JOBS = $(python -c "import sys,json;print(json.dumps(sys.argv[1].split()))" "$JOBS")"
  echo "SPLITS = $(python -c "import sys,json;print(json.dumps(sys.argv[1].split()))" "$SPLITS")"
  cat kaggle/kernel/run_jobs.py; } > $D/run_jobs.py
cat > $D/kernel-metadata.json <<JSON
{"id": "$U/$K", "title": "$K", "code_file": "run_jobs.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$U/ds201-slu-bundle"], "competition_sources": [], "kernel_sources": []}
JSON
kaggle kernels push -p "$(cygpath -w "$PWD/$D" 2>/dev/null || echo "$D")"
