#!/bin/bash

#SBATCH --job-name=master_db_test
#SBATCH --output=/u/camposmo/master_db_test_%j.log
#SBATCH --error=/u/camposmo/master_db_test_%j.err
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=fabian.campos@deltares.nl

echo "=== Test job started on $(hostname) at $(date) ==="

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

# Load environment variables (API tokens etc.)
if [ -f ~/MS5_RAGSS/.env ]; then set -a; source ~/MS5_RAGSS/.env; set +a; fi

export EXTRACT_TEST_MODE=1
export EXTRACT_DOC_INDEX=26

python3 -u ~/MS5_RAGSS/workflows/geological_cross_sections/master_script_create_database.py

echo "=== Test job finished at $(date) ==="
