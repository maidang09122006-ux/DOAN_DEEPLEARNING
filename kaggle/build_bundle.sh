#!/bin/bash
# Đóng gói code + data đã xử lý thành Kaggle Dataset PRIVATE "ds201-slu-bundle".
# Dùng: bash kaggle/build_bundle.sh <kaggle_username> [create|version]
set -e
cd "$(dirname "$0")/.."
U=${1:?kaggle username}; MODE=${2:-create}
B=kaggle/bundle; rm -rf $B; mkdir -p $B/data/processed
cp -r slu train.py configs $B/
mkdir -p $B/scripts && cp scripts/eval_suite.py $B/scripts/   # GĐ4: chấm suite ngay trên Kaggle
cp -r data/processed/vnslu data/processed/phoatis $B/data/processed/
find $B -name __pycache__ -prune -exec rm -rf {} +
cat > $B/dataset-metadata.json <<JSON
{"title": "ds201-slu-bundle", "id": "$U/ds201-slu-bundle", "licenses": [{"name": "unknown"}]}
JSON
BW=$(cygpath -w "$PWD/$B" 2>/dev/null || echo "$B")   # CLI trên Windows lỗi với đường dẫn tương đối dạng a/b
if [ "$MODE" = create ]; then kaggle datasets create -p "$BW" --dir-mode zip   # mặc định PRIVATE
else kaggle datasets version -p "$BW" --dir-mode zip -m "update $(date +%m%d-%H%M)"; fi
