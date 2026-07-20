#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8g
#SBATCH --time=00:10:00
#SBATCH --job-name=eff
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
python code/efficiency_bench.py
