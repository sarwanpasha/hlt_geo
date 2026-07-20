#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32g
#SBATCH --time=00:40:00
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
export SCENE=$1
python code/raycorr_bench.py
