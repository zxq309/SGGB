#!/usr/bin/env bash
# =============================================================================
# run_dataset_suite.sh — 一个数据集的核心复现实验：6 次训练 + 2 次梯度探针
# 用法：
#   bash run_dataset_suite.sh afo     configs/afo.yaml     yolo26s.pt 0
#   bash run_dataset_suite.sh heridal configs/heridal.yaml yolo26s.pt 0
# 参数：<数据集名> <data.yaml> <预训练模型> <GPU设备号>
# 产出：
#   runs/detect/<name>_base_s{0,1,2}/ , <name>_sggb_s{0,1,2}/   (含 results.csv / best.pt)
#   gradflow_<name>_{baseline,sggb}/                            (机制图原料)
# 跑完后保留 runs 中的 6 份 results.csv 与两个 gradflow_ 目录。
# =============================================================================
set -euo pipefail
NAME=${1:?数据集名}; DATA=${2:?data.yaml}; MODEL=${3:-yolo26s.pt}; DEV=${4:-0}
IMGSZ=1280; EPOCHS=100; BATCH=4
export CDG_BETA=0.0 DAS_W=0.0   # 只测 SGGB，关 CDG/DAS

echo "===== [$NAME] 训练 baseline x3 + SGGB-cos x3 @${IMGSZ} ====="
for S in 0 1 2; do
  echo "--- baseline seed $S ---"
  SGGB_LAMBDA=0.0 SGGB_SCHEDULE= \
    yolo detect train model="$MODEL" data="$DATA" imgsz=$IMGSZ epochs=$EPOCHS batch=$BATCH \
    optimizer=AdamW lr0=0.002 cos_lr=True close_mosaic=10 amp=False \
    seed=$S device="$DEV" name="${NAME}_base_s$S" exist_ok=True

  echo "--- SGGB-cos seed $S ---"
  SGGB_LAMBDA=0.5 SGGB_SCHEDULE=cosine \
    yolo detect train model="$MODEL" data="$DATA" imgsz=$IMGSZ epochs=$EPOCHS batch=$BATCH \
    optimizer=AdamW lr0=0.002 cos_lr=True close_mosaic=10 amp=False \
    seed=$S device="$DEV" name="${NAME}_sggb_s$S" exist_ok=True
done

BASE=runs/detect/${NAME}_base_s0/weights/best.pt
SGGB=runs/detect/${NAME}_sggb_s0/weights/best.pt

echo "===== [$NAME] 梯度流探针（机制 Fig.4/5）====="
python gradflow_probe.py --weights "$BASE" --data "$DATA" --imgsz $IMGSZ \
  --batch 2 --nbatches 4 --lam 0.5 --device "$DEV" --out "gradflow_${NAME}_baseline"
python gradflow_probe.py --weights "$SGGB" --data "$DATA" --imgsz $IMGSZ \
  --batch 2 --nbatches 4 --lam 0.5 --device "$DEV" --out "gradflow_${NAME}_sggb"

echo "===== [$NAME] 完成：runs 中 6 份 results.csv + gradflow_${NAME}_* ====="
