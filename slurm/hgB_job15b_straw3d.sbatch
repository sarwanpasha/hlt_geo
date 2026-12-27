#!/bin/bash
#SBATCH -J hgB_job15b_straw
#SBATCH -A <ACCOUNT>
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -o <PROJECT_ROOT>/logs/hgB_job15b_straw_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/hgB_job15b_straw_%j.err

set -e
source <PROJECT_ROOT>/env.sh
echo "=== START hgB_job15b_straw on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u <PROJECT_ROOT>/experiments/run_job15b_straw3d.py

echo "=== END hgB_job15b_straw at $(date) ==="
