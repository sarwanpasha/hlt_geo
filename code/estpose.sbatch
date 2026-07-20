#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH --job-name=estpose
cd <PROJECT_ROOT>
source venv_mast3r/bin/activate
export PL=/tmp/pylibs_$USER
python -m pip install --no-cache-dir --target=$PL roma >/dev/null 2>&1
export PYTHONPATH=$PL:$PYTHONPATH
export SEQ=seq-01 NFR=12 STEP=25
for S in chess fire heads office pumpkin redkitchen stairs; do
  export SCENE=$S
  echo "==== ESTPOSE SCENE $S ===="
  python code/estpose_bench.py || echo "FAIL $S"
done
echo ALL_DONE_ESTPOSE
