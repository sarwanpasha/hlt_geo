#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH --job-name=dust3r
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
export HF_HOME=/tmp/hf_$USER
export HUGGINGFACE_HUB_CACHE=/tmp/hf_$USER
mkdir -p $HF_HOME
export BACKBONE=dust3r SEQ=seq-01 NFR=16 STEP=25
for S in chess fire heads office pumpkin redkitchen stairs; do
  export SCENE=$S
  echo "==== DUST3R SCENE $S ===="
  python code/sota_bench_bb.py || echo "FAIL $S"
done
echo ALL_DONE_DUST3R
