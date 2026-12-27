#!/bin/bash
#SBATCH -J hgB_job15_bio
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A <ACCOUNT>
#SBATCH --time=00:50:00
#SBATCH -o <PROJECT_ROOT>/logs/hgB_job15_bio_%j.out
#SBATCH -e <PROJECT_ROOT>/logs/hgB_job15_bio_%j.err

set -euo pipefail

module load gcc/13.2.0
module load cuda/12.8
module load python3/3.11.8
source <PROJECT_ROOT>/env.sh
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export PYTHONPATH=<PROJECT_ROOT>/ext/mast3r:<PROJECT_ROOT>/ext/mast3r/dust3r:<PROJECT_ROOT>/ext/mast3r/dust3r/croco:<PROJECT_ROOT>/ext/vggt:<PROJECT_ROOT>:${PYTHONPATH:-}

echo "=== START hgB_job15_bio on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

echo ">>> Running Job 15A: C3VDv2 Clinical Colonoscopy 3D Reconstruction & Morphometry <<<"
python3 -u <PROJECT_ROOT>/experiments/run_job15a_c3vdv2.py

echo ">>> Running Job 15B: Straw3D-Freshness 4D Biological Senescence & Phenotyping <<<"
python3 -u <PROJECT_ROOT>/experiments/run_job15b_straw3d.py

echo "=== END hgB_job15_bio at $(date) ==="
