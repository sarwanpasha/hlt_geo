#!/bin/bash
#SBATCH -J hgN_13a_val
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A <ACCOUNT>
#SBATCH --time=01:00:00
#SBATCH -o <PROJECT_ROOT>/logs/hgN_13a_val_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/hgN_13a_val_%j.err

set -euo pipefail
module load gcc/13.2.0
module load cuda/12.8
module load python3/3.11.8
source <PROJECT_ROOT>/env.sh
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export PYTHONPATH=<PROJECT_ROOT>/ext/mast3r:<PROJECT_ROOT>/ext/mast3r/dust3r:<PROJECT_ROOT>/ext/mast3r/dust3r/croco:<PROJECT_ROOT>/ext/vggt:<PROJECT_ROOT>:${PYTHONPATH:-}

echo "=== START hgN_13a_val on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -u <PROJECT_ROOT>/experiments/run_job13a_val_speed_vggt.py
echo "=== END hgN_13a_val at $(date) ==="
