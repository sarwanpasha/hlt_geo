#!/bin/bash
#SBATCH --job-name=hltgeo_cpu
#SBATCH --partition=cpu
#SBATCH --account=<ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
cd <PROJECT_ROOT>
export OMP_NUM_THREADS=8
srun python3 code/$1
