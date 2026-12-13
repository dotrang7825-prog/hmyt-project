#!/usr/bin/env bash
# Chạy mọi thí nghiệm trên máy/server riêng (trên Kaggle: mỗi Version chạy 1 thí nghiệm, xem HUONG_DAN.md).
set -e
SET=${1:-}; OIA=${2:-}   # bash run_all.sh "<SET>" "<thư mục OIA-ODIR>"
for e in e2_dcnet_resnet101 e3_convnext_dcnet e4_convnext_xattn e6_proposed_full e7_full_no_clinical \
         e5b_xattn_clin_film e5_xattn_clin_concat e3b_effnetb3_dcnet e1_li2021_resnet50_sum \
         a1_full_no_aux a2_full_bce a3_full_dcnet_fusion a4_full_frozen_backbone a3b_dcnet_bce e7b_final_no_clinical a1b_final_no_aux; do
  bash run_experiment.sh $e "$SET" "$OIA"
done
python baseline_clinical.py --annotations "$(python -c "from src.utils import load_config; print(load_config('configs/base.yaml','$SET'.split())['data']['annotations'])")" --splits runs/splits.csv
python summarize.py --runs runs
