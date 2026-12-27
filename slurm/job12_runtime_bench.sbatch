#!/bin/bash
#SBATCH -J job12_runtime_bench
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A <ACCOUNT>
#SBATCH --time=00:30:00
#SBATCH -o <PROJECT_ROOT>/logs/job12_runtime_bench_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/job12_runtime_bench_%j.err

set -euo pipefail

module load gcc/13.2.0
module load cuda/12.8
module load python3/3.11.8
source <PROJECT_ROOT>/env.sh
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export JOB11_OUT=<PROJECT_ROOT>/results/job12
export PYTHONPATH=<PROJECT_ROOT>:${PYTHONPATH:-}

echo "=== START job12_runtime_bench on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

python3 -u <PROJECT_ROOT>/experiments/check_job12_correctness.py
python3 -u <PROJECT_ROOT>/experiments/run_job12_runtime_bench.py

echo "=== END job12_runtime_bench at $(date) ==="
