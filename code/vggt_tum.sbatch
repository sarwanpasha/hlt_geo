#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem=64g
#SBATCH --cpus-per-task=12
#SBATCH --job-name=vggt_tum
#SBATCH --output=slurm-%j.out
cd <PROJECT_ROOT>
source <CONDA_ENV>/etc/profile.d/conda.sh
conda activate base
source venv_mast3r/bin/activate
export HF_HOME=/tmp/hf_$USER
export TUMROOT=<SCRATCH_WS>/data
declare -A CAMS=( [rgbd_dataset_freiburg1_xyz]=freiburg1 [rgbd_dataset_freiburg2_xyz]=freiburg2 [rgbd_dataset_freiburg3_long_office_household]=freiburg3 )
for SEQ in rgbd_dataset_freiburg1_xyz rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_long_office_household; do
  export SEQ CAM=${CAMS[$SEQ]}
  echo "=== VGGT $SEQ ($CAM) ==="
  export NFR=28 VOX=0.04
  python code/vggt_bench_tum.py
done
echo ALL_VGGT_TUM_DONE
