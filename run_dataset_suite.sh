#!/usr/bin/env bash
# =============================================================================
# run_dataset_suite.sh — 一个数据集的完整最小集：6 训练 + 2 探针
# 用法：
#   bash run_dataset_suite.sh afo   ultralytics/cfg/datasets/afo.yaml       yolo26s.pt 0
#   bash run_dataset_suite.sh heridal ultralytics/cfg/datasets/heridal.yaml yolo26s.pt 0
# 参数：<数据集名> <data.yaml> <预训练模型> <GPU设备号>
# 产出：
#   runs/detect/<name>_base_s{0,1,2}/ , <name>_sggb_s{0,1,2}/   (含 results.csv / best.pt)
#   gradflow_<name>_{baseline,sggb}/                            (机制图原料)
#   figure_<name>_1280/                                         (PR + 检测对比)
# 跑完把 runs 里 6 个 results.csv、两个 gradflow_ 目录、figure_ 目录打包发回。
# =============================================================================
set -e
NAME=${1:?数据集名}; DATA=${2:?data.yaml}; MODEL=${3:-yolo26s.pt}; DEV=${4:-0}
IMGSZ=1280; EPOCHS=100
export CDG_BETA=0.0 DAS_W=0.0   # 只测 SGGB，关 CDG/DAS

echo "===== [$NAME] 训练 baseline x3 + SGGB-cos x3 @${IMGSZ} ====="
for S in 0 1 2; do
  echo "--- baseline seed $S ---"
  SGGB_LAMBDA=0.0 SGGB_SCHEDULE= \
    yolo detect train model=$MODEL data=$DATA imgsz=$IMGSZ epochs=$EPOCHS \
    seed=$S device=$DEV name=${NAME}_base_s$S exist_ok=True

  echo "--- SGGB-cos seed $S ---"
  SGGB_LAMBDA=0.5 SGGB_SCHEDULE=cosine \
    yolo detect train model=$MODEL data=$DATA imgsz=$IMGSZ epochs=$EPOCHS \
    seed=$S device=$DEV name=${NAME}_sggb_s$S exist_ok=True
done

BASE=runs/detect/${NAME}_base_s0/weights/best.pt
SGGB=runs/detect/${NAME}_sggb_s0/weights/best.pt

echo "===== [$NAME] 梯度流探针（机制 Fig.4/5）====="
python gradflow_probe.py --weights $BASE --data $DATA --imgsz $IMGSZ \
  --batch 2 --nbatches 4 --lam 0.5 --device $DEV --out gradflow_${NAME}_baseline
python gradflow_probe.py --weights $SGGB --data $DATA --imgsz $IMGSZ \
  --batch 2 --nbatches 4 --lam 0.5 --device $DEV --out gradflow_${NAME}_sggb

echo "===== [$NAME] PR + 检测对比探针（Fig.11/12）====="
python figure_data_probe.py --weights-base $BASE --weights-sggb $SGGB \
  --data $DATA --imgsz $IMGSZ --ncompare 6 --conf-vis 0.25 \
  --device $DEV --out figure_${NAME}_1280

echo "===== [$NAME] 完成。请打包 runs 6 份 results.csv + gradflow_${NAME}_* + figure_${NAME}_1280 发回 ====="
