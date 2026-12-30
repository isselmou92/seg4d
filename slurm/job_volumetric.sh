#!/bin/bash
# ============================================================================
# job_volumetric.sh — Step 2: TotalSegmentator on volumetric series
# Requires GPU.  Results are shared by all dynamic models.
# ============================================================================

#SBATCH --job-name=seg4d_volumetric
#SBATCH --output=logs/volumetric_%j.out
#SBATCH --error=logs/volumetric_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

set -euo pipefail
PASSED_DATA_DIR="${DATA_DIR:-}"

source "/msc/home/q79vkrob/ai_segmentation/seg4d/slurm/cluster.env"

if [ -n "${PASSED_DATA_DIR}" ]; then
    DATA_DIR="${PASSED_DATA_DIR}"
fi

echo "===== seg4d volumetric  [job ${SLURM_JOB_ID}] ====="
echo "  Container : $CONTAINER"
echo "  Data dir  : $DATA_DIR"
echo "  Started   : $(date)"

mkdir -p logs

singularity exec \
    --nv \
    --bind "${DATA_DIR}:/data" \
    "${CONTAINER}" \
    python -m seg4d run \
        --data_dir /data \
        --steps volumetric \
        --device gpu

echo "  Finished  : $(date)"
