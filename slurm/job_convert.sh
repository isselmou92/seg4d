#!/bin/bash
# ============================================================================
# job_convert.sh — Step 1: convert DICOMs to NIfTI
# CPU-only job; no GPU needed.
# ============================================================================

#SBATCH --job-name=seg4d_convert
#SBATCH --output=logs/convert_%j.out
#SBATCH --error=logs/convert_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4              
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

set -euo pipefail
source "/msc/home/q79vkrob/ai_segmentation/seg4d/slurm/cluster.env"

echo "===== seg4d convert  [job ${SLURM_JOB_ID}] ====="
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
        --steps convert

echo "  Finished  : $(date)"
