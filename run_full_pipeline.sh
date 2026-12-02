#!/bin/bash
# End-to-end pipeline: PDFs -> Docling -> map candidates -> map alignments + linked-section CPT
# review -> section descriptions -> ML training.
#
# Submit with `sbatch run_full_pipeline.sh` or run directly with `bash run_full_pipeline.sh`.
# Select stages with STAGES (default: all), e.g. STAGES="descriptions train" sbatch run_full_pipeline.sh
# Stages: docling discover alignments descriptions train
#
# Optional overrides: CONDA_ENV, DOCLING_DIR, ALIGNMENTS, DESCRIPTIONS, DESCRIPTION_ARGS,
# TRAIN_STEPS, TRAIN_BATCH, TRAIN_HOLDOUT, TRAIN_OUT, DEVICE

#SBATCH --job-name=ms5_full_pipeline
#SBATCH --output=full_pipeline_%j.log
#SBATCH --error=full_pipeline_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00

set -euo pipefail

REPO="${REPO:-$HOME/MS5/MS5_RAGSS}"
CONDA_ENV="${CONDA_ENV:-ms5_2}"
STAGES="${STAGES:-docling discover alignments descriptions train}"
XS="$REPO/workflows/geological_cross_sections"
DOCLING_DIR="${DOCLING_DIR:-/p/11212711-ragsms5/finegrained_cross_sections/docling}"
ALIGNMENTS="${ALIGNMENTS:-$REPO/map_alignments.json}"
DESCRIPTIONS="${DESCRIPTIONS:-$REPO/section_descriptions.json}"
DESCRIPTION_ARGS="${DESCRIPTION_ARGS:-}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
TRAIN_BATCH="${TRAIN_BATCH:-16}"
TRAIN_HOLDOUT="${TRAIN_HOLDOUT:-9}"
TRAIN_OUT="${TRAIN_OUT:-$REPO/ml_figure.png}"
DEVICE="${DEVICE:-cuda}"

echo "=== Pipeline started on $(hostname) at $(date); stages: $STAGES ==="

source /opt/miniforge3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

# Load environment variables (API tokens etc.)
if [ -f "$REPO/.env" ]; then set -a; source "$REPO/.env"; set +a; fi

export PYTHONPATH="$REPO:${PYTHONPATH:-}"
cd "$REPO"

run_stage() {
    local name="$1"
    shift
    echo "=== [$name] started at $(date) ==="
    "$@"
    echo "=== [$name] finished at $(date) ==="
}

for stage in $STAGES; do
    case "$stage" in
        docling)
            # Skips PDFs that already have .pkl and .md files.
            run_stage docling python3 -u "$XS/pdf_conversion/convert_pdfs_to_docling.py"
            ;;
        discover)
            # RunConfig defaults to discover mode; writes map_candidates_repaired.json.
            # Edit it to set `selected` per map before the next stage if you want a manual review.
            run_stage discover python3 -u "$XS/maps/extract_map_alignments.py"
            ;;
        alignments)
            # Map-alignment extraction followed by linked-section CPT review; both reuse their caches.
            run_stage alignments python3 -u "$XS/maps/map_section_cpt_pipeline.py"
            ;;
        descriptions)
            # shellcheck disable=SC2086
            run_stage descriptions python3 -u "$XS/descriptions/backfill_descriptions.py" \
                --alignments "$ALIGNMENTS" --docling-dir "$DOCLING_DIR" \
                --out "$DESCRIPTIONS" $DESCRIPTION_ARGS
            ;;
        train)
            run_stage train python3 -u "$REPO/ms5_ragss/ml/train_figure.py" \
                --descriptions "$DESCRIPTIONS" --device "$DEVICE" --steps "$TRAIN_STEPS" \
                --batch "$TRAIN_BATCH" --holdout "$TRAIN_HOLDOUT" --out "$TRAIN_OUT"
            ;;
        *)
            echo "Unknown stage: $stage" >&2
            exit 1
            ;;
    esac
done

echo "=== Pipeline finished at $(date) ==="
