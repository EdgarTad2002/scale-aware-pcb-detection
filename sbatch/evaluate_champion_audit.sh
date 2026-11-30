#!/bin/bash
#SBATCH --job-name=champion_audit
#SBATCH --partition=research
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm_champion_audit_%j.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
cd "$PROJECT_ROOT"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/champion_audit_${SLURM_JOB_ID:-local}"

python tools/evaluate_champion_audit.py run --output "$1" --device 0
