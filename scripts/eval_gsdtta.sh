#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/eval_gsdtta.sh [DATASET] [MODEL] [SEVERITY] [GPU_ID]
# Example:
#   bash scripts/eval_gsdtta.sh modelnet dgcnn 5 0
#   bash scripts/eval_gsdtta.sh scanobjectnn curvenet 5 0

DATASET="${1:-modelnet}"
MODEL="${2:-dgcnn}"
SEVERITY="${3:-5}"
GPU_ID="${4:-0}"

if [ "$DATASET" = "modelnet" ]; then
    CFG_DIR="modelnetc"
elif [ "$DATASET" = "scanobjectnn" ]; then
    CFG_DIR="scanobjectnnc"
elif [ "$DATASET" = "shapenet" ]; then
    CFG_DIR="shapenetc"
else
    echo "Unsupported dataset: $DATASET (choose from: modelnet, scanobjectnn, shapenet)"
    exit 1
fi

MODEL_PATH="cor_exp/${DATASET}/${MODEL}/model_best_test.pth"
EXP_CONFIG="configs/${CFG_DIR}/gft/${MODEL}.yaml"
OUTPUT_PATH="./baseline/${CFG_DIR}/${MODEL}/${MODEL}_gsdtta_sev${SEVERITY}.txt"

mkdir -p "$(dirname "$OUTPUT_PATH")"

CORRUPTIONS=(
    uniform gaussian background impulse upsampling
    distortion_rbf distortion_rbf_inv density density_inc
    shear rotation cutout distortion occlusion lidar
)

for cor in "${CORRUPTIONS[@]}"; do
    echo "=== Evaluating GSDTTA | dataset=${DATASET} model=${MODEL} corruption=${cor} severity=${SEVERITY} ==="
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
        --entry test \
        --model-path "${MODEL_PATH}" \
        --exp-config "${EXP_CONFIG}" \
        --severity "${SEVERITY}" \
        --corruption "${cor}" \
        --unmask 100 \
        --iter 10 \
        --output "${OUTPUT_PATH}"
done
