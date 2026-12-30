#!/bin/bash
# ============================================================================
# job_compare.sh — Final step: compare all model results
# CPU-only; fast.
# ============================================================================

#SBATCH --job-name=seg4d_compare
#SBATCH --output=logs/compare_%j.out
#SBATCH --error=logs/compare_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=cpu

set -euo pipefail
PASSED_DATA_DIR="${DATA_DIR:-}"

source "/msc/home/q79vkrob/ai_segmentation/seg4d/slurm/cluster.env"

if [ -n "${PASSED_DATA_DIR}" ]; then
    DATA_DIR="${PASSED_DATA_DIR}"
fi

echo "===== seg4d compare  [job ${SLURM_JOB_ID}] ====="
echo "  Data dir  : $DATA_DIR"
echo "  Started   : $(date)"

mkdir -p logs

singularity exec \
    --bind "${DATA_DIR}:/data" \
    "${CONTAINER}" \
    python scripts/compare_results.py \
        --data_dir  /data \
        --output_dir /data

echo "  Comparison table : ${DATA_DIR}/comparison_table.csv"
echo "  Comparison chart : ${DATA_DIR}/comparison_chart.png"
echo "  Finished  : $(date)"
