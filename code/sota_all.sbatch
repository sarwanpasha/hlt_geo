#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=01:00:00
#SBATCH --job-name=sota_all
#SBATCH --output=logs/sota_all_%j.out
cd <PROJECT_ROOT>
source <CONDA_ENV>/etc/profile.d/conda.sh
conda activate base
for SC in chess fire heads office pumpkin redkitchen stairs; do
  export SCENE=$SC SEQ=seq-01 NFR=16 STEP=25
  echo "===== SCENE $SC ====="
  python code/sota_bench.py
done
echo ALLDONE
