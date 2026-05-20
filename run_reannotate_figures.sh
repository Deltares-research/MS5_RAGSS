#!/bin/bash

#SBATCH --job-name=reannotate_vlm
#SBATCH --output=/u/camposmo/reannotate_vlm_%j.log
#SBATCH --error=/u/camposmo/reannotate_vlm_%j.err
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=fabian.campos@deltares.nl

echo "=== Job started on $(hostname) at $(date) ==="

# ---------------------------------------------------------------------------
# Wait for Ollama on port 11434 to be responsive (max 60s)
# The Ollama server is expected to already be running on this node.
# ---------------------------------------------------------------------------
echo "Waiting for Ollama on port 11434..."
for i in $(seq 1 30); do
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "Ollama ready after ${i}x2s."
        break
    fi
    sleep 2
done

if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "ERROR: Ollama not responding on port 11434. Aborting."
    exit 1
fi

echo "Ollama is up. Model will be loaded on first request (retry logic handles load time)."

# ---------------------------------------------------------------------------
# Run reannotation
# ---------------------------------------------------------------------------
source /opt/miniforge3/etc/profile.d/conda.sh
conda activate ms5

echo "=== Starting reannotation at $(date) ==="
python3 -u ~/MS5_RAGSS/workflows/geological_cross_sections/reannotate_figures_vlm.py

echo "=== Job finished at $(date) ==="
