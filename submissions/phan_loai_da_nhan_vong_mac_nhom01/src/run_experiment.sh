#!/usr/bin/env bash
# Chạy trọn MỘT thí nghiệm: huấn luyện 3 fold -> phân tích -> (nếu có lâm sàng) vai trò lâm sàng
# -> Grad-CAM tự động -> (nếu có EXT) đánh giá test ngoài off-site/on-site -> nén kết quả (không gồm .pt).
#   bash run_experiment.sh <tên_thí_nghiệm> "<SET>" "<thư mục gốc OIA-ODIR, tuỳ chọn>"
set -e
EXP=$1; SET=${2:-}; EXT=${3:-}
python train.py --config configs/$EXP.yaml --set $SET
ANN=$(python -c "from src.utils import load_config; print(load_config('configs/$EXP.yaml', '$SET'.split())['data']['annotations'])")
python analysis.py --run runs/$EXP --annotations "$ANN" --n_boot 1000
if python -c "from src.utils import load_config; import sys; sys.exit(0 if load_config('configs/$EXP.yaml', '$SET'.split())['model']['clinical']!='none' else 1)"; then
  python clinical_importance.py --run runs/$EXP --set $SET
fi
python gradcam.py --run runs/$EXP --auto || echo "[cảnh báo] Grad-CAM lỗi – bỏ qua"
if [ -n "$EXT" ]; then
  python external_test.py --run runs/$EXP --oia_root "$EXT"
fi
cp runs/splits.csv runs/$EXP/ 2>/dev/null || true
zip -qr results_$EXP.zip runs/$EXP -x "*.pt"
echo "XONG: results_$EXP.zip"
