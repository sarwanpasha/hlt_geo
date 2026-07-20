#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:40:00
#SBATCH --job-name=sota
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
export SCENE=$1 SEQ=seq-01 NFR=16 STEP=25
python code/sota_bench.py
