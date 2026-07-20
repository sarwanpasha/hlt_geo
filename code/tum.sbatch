#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem=48g
#SBATCH --cpus-per-task=8
#SBATCH --job-name=tum_bench
#SBATCH --output=slurm-%j.out
cd <PROJECT_ROOT>
source <CONDA_ENV>/etc/profile.d/conda.sh
conda activate base
source venv_mast3r/bin/activate
export HF_HOME=/tmp/hf_$USER
export TUMROOT=<SCRATCH_WS>/data
BB=${BB:-mast3r}
declare -A CAMS=( [rgbd_dataset_freiburg1_xyz]=freiburg1 [rgbd_dataset_freiburg2_xyz]=freiburg2 [rgbd_dataset_freiburg3_long_office_household]=freiburg3 )
for SEQ in rgbd_dataset_freiburg1_xyz rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_long_office_household; do
  export SEQ CAM=${CAMS[$SEQ]} BACKBONE=$BB
  echo "=== $SEQ ($CAM) bb=$BB ==="
  python code/sota_bench_tum.py
done
echo ALL_TUM_DONE
