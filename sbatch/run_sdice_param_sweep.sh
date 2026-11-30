#!/bin/bash
#SBATCH --job-name=sdice_param_sweep
#SBATCH --partition=research
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_sdice_sweep_%j.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "$PROJECT_ROOT"

EXP_NAME="$1"
LAMBDA_DICE="$2"
SMOOTH_DICE="$3"
STAGE_WEIGHTS="${4:-}"

STAGE_ARGS=""
if [ -n "$STAGE_WEIGHTS" ]; then
    STAGE_ARGS="--stage-weights $STAGE_WEIGHTS"
fi

python train.py \
    --weights yolo26s.pt \
    --data datasets/pcb-native-res-reviewed-v2-candidate-20261106/data.yaml \
    --imgsz 1280 \
    --batch 8 \
    --epochs 100 \
    --agwd-ota \
    --squared-dice \
    --lambda-dice "$LAMBDA_DICE" \
    --smooth-dice "$SMOOTH_DICE" \
    $STAGE_ARGS \
    --run-key "$EXP_NAME"
