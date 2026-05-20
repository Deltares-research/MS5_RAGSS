#!/bin/bash
#SBATCH --job-name=test_vlm
#SBATCH --output=/u/camposmo/test_vlm_%j.log
#SBATCH --partition=gpu-shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

python3 -u ~/MS5_RAGSS/test_vlm.py
