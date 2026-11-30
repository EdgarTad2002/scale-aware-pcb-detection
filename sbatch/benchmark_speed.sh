#!/bin/bash
#SBATCH --job-name=bench_speed
#SBATCH --partition=research
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm_bench_%j.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "$PROJECT_ROOT"

python tools/benchmark_speed.py \
    --project-root "$PROJECT_ROOT" \
    --device 0 \
    --max-det 1000 \
    --warmup 30 \
    --num-iters 100 "$@"
