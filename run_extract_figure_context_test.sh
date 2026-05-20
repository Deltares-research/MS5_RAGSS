#!/bin/bash

#SBATCH --job-name=extract_fig_test
#SBATCH --output=/u/camposmo/extract_fig_test_%j.log
#SBATCH --error=/u/camposmo/extract_fig_test_%j.err
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=fabian.campos@deltares.nl

echo "=== Test job started on $(hostname) at $(date) ==="

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

export EXTRACT_TEST_MODE=1
export EXTRACT_DOC_FILTER="1208254-019-GEO-0002-v02-r-Dijken op Veen II"

python3 -u ~/MS5_RAGSS/workflows/geological_cross_sections/extract_figure_context.py

echo "=== Test job finished at $(date) ==="
