#!/bin/bash

#SBATCH --job-name=master_db_test
#SBATCH --output=master_db_test_%j.log
#SBATCH --error=master_db_test_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=eleni.smyrniou@deltares.nl

echo "=== Test job started on $(hostname) at $(date) ==="

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5_2

# Load environment variables (API tokens etc.)
if [ -f ~/MS5/MS5_RAGSS/.env ]; then set -a; source ~/MS5/MS5_RAGSS/.env; set +a; fi

#export EXTRACT_TEST_MODE=1
#export EXTRACT_DOC_INDEX=5
#python3 -u ~/MS5/MS5_RAGSS/test_llm_connection.py
python3 -u ~/MS5/MS5_RAGSS/workflows/geological_cross_sections/database/master_script_create_database.py

echo "=== Test job finished at $(date) ==="
