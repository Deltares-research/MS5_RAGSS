#!/bin/bash

#SBATCH --job-name=extract_fig_ctx
#SBATCH --output=/u/camposmo/extract_fig_ctx_%j.log
#SBATCH --error=/u/camposmo/extract_fig_ctx_%j.err
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=fabian.campos@deltares.nl

echo "=== Job started on $(hostname) at $(date) ==="

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

python3 -u ~/MS5_RAGSS/workflows/geological_cross_sections/extract_figure_context.py

echo "=== Job finished at $(date) ==="
