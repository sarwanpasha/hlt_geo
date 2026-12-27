#!/bin/bash
#SBATCH -J job6b_theory_fix
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A <ACCOUNT>
#SBATCH --time=00:45:00
#SBATCH -o <PROJECT_ROOT>/logs/job6b_theory_fix_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/job6b_theory_fix_%j.err

set -euo pipefail

module load gcc/13.2.0
module load cuda/12.8
module load python3/3.11.8
source <PROJECT_ROOT>/venv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=<PROJECT_ROOT>:${PYTHONPATH:-}

echo "=== START job6b_theory_fix on $(hostname) at $(date) ==="
nproc
python3 -u <PROJECT_ROOT>/experiments/run_job6b_theory_fix.py
echo "=== END job6b_theory_fix at $(date) ==="
