#!/bin/bash
#SBATCH -J job6_theory_cpu
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A <ACCOUNT>
#SBATCH --time=02:00:00
#SBATCH -o <PROJECT_ROOT>/logs/job6_theory_cpu_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/job6_theory_cpu_%j.err

set -euo pipefail

module load gcc/13.2.0
module load cuda/12.8
module load python3/3.11.8
source <PROJECT_ROOT>/venv/bin/activate
export HF_HOME=<PROJECT_ROOT>/hf_cache
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export PYTHONPATH=<PROJECT_ROOT>/ext/mast3r:<PROJECT_ROOT>/ext/mast3r/dust3r:<PROJECT_ROOT>/ext/mast3r/dust3r/croco:<PROJECT_ROOT>/ext/vggt:<PROJECT_ROOT>:${PYTHONPATH:-}

echo "=== START job6_theory_cpu on $(hostname) at $(date) ==="
nproc

python3 -u <PROJECT_ROOT>/experiments/run_job6_theory_cpu.py

echo "=== END job6_theory_cpu at $(date) ==="
