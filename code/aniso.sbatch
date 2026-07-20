#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16g
#SBATCH --time=00:20:00
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
cd code
echo "=== GROK SPEC (u=[0,0,1], diagonal Sigma) ==="
python aniso_synth.py
echo "=== PI VARIANT (u=[1,1,1], NON-diagonal Sigma) ==="
python aniso_synth2.py
echo ALLDONE
