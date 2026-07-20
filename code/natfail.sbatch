#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem=48g
#SBATCH --cpus-per-task=8
#SBATCH --job-name=natfail
#SBATCH --output=slurm-%j.out
cd <PROJECT_ROOT>
source <CONDA_ENV>/etc/profile.d/conda.sh
conda activate base
source venv_mast3r/bin/activate
export HF_HOME=/tmp/hf_$USER
export TUMROOT=<SCRATCH_WS>/data
export BACKBONE=mast3r
declare -A CAMS=( [rgbd_dataset_freiburg1_xyz]=freiburg1 [rgbd_dataset_freiburg2_xyz]=freiburg2 [rgbd_dataset_freiburg3_long_office_household]=freiburg3 )
for SEQ in rgbd_dataset_freiburg1_xyz rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_long_office_household; do
  export SEQ CAM=${CAMS[$SEQ]}
  echo "=== NATFAIL $SEQ ($CAM) ==="
  python code/natural_fail.py
done
echo ALL_NATFAIL_DONE
