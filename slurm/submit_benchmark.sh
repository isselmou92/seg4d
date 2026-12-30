#!/bin/bash
# ============================================================================
# submit_benchmark.sh — submit the full benchmark pipeline as a SLURM job chain
#
# Usage:
#   bash slurm/submit_benchmark.sh [--dry-run]
#
# Jobs submitted (with --dependency=afterok so each waits for the previous):
#
#   1. convert      DICOM -> NIfTI (CPU)
#   2. volumetric   TotalSegmentator 3D+t (GPU)
#   3a. dynamic     SAM3        boxes   -> results_sam3
#   3b. dynamic     MedSAM2     boxes   -> results_medsam2_boxes
#   3c. dynamic     MedSAM2     reslice -> results_medsam2_reslice
#      (3b and 3c run in parallel after step 2)
#   4. compare      compare_results.py (CPU, runs after all 3x)
#
# Prerequisites:
#   - cluster.env edited with your paths and HF_TOKEN
#   - seed_boxes.json already placed in DATA_DIR  (create it locally first,
#     see slurm/README.md "Interactive seeds" section)
#   - Singularity container built and at $CONTAINER
#   - MedSAM2 checkpoint at $CHECKPOINTS_DIR
# ============================================================================

# ============================================================================
# submit_benchmark.sh 
# ============================================================================

set -euo pipefail
SCRIPT_DIR="/msc/home/q79vkrob/ai_segmentation/seg4d/slurm"
source "${SCRIPT_DIR}/cluster.env"

# says which step to do first
STEP="${1:-volumetric}"
DATA_DIR="${2:-$DATA_DIR}"
export DATA_DIR

GPU_ARGS=(--partition=gpu --qos=a100 --gres=gpu:a100:1)

mkdir -p "${SCRIPT_DIR}/../logs"

get_jid() {
    awk '{print $NF}'
}

echo "========================================================"
echo " seg4d benchmark — (Step: ${STEP})"
echo "========================================================"
echo "  Container    : ${CONTAINER}"
echo "  Data dir     : ${DATA_DIR}"
echo ""

case "${STEP}" in

    "volumetric")
        echo "--> Sending step 1: volumetric (TotalSegmentator na A100)..."
        JID_VOLUMETRIC=$(sbatch "${GPU_ARGS[@]}" "${SCRIPT_DIR}/job_volumetric.sh" | get_jid)
        echo "    Submitted volumetric: job ${JID_VOLUMETRIC}"
        
        echo "--> Planning to continue the script execution after the job ${JID_VOLUMETRIC} finishes ..."
        sbatch --partition=cpu --dependency=afterok:${JID_VOLUMETRIC} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh sam3 \"${DATA_DIR}\"" > /dev/null
        ;;

    "sam3")
        echo "--> Sending step 2: dynamic_sam3 (SAM3 na A100)..."
        JID_SAM3=$(sbatch "${GPU_ARGS[@]}" \
            --export=ALL,MODEL=sam3,SEED_MODE=boxes,RESULTS_DIR=results_sam3 \
            --job-name=seg4d_sam3 \
            "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
        echo "    Submitted dynamic_sam3: job ${JID_SAM3}"
        
        echo "--> Planning to continue the script execution after the job ${JID_SAM3}  finishes..."
        sbatch --partition=cpu --dependency=afterok:${JID_SAM3} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh m2_boxes \"${DATA_DIR}\"" > /dev/null
        ;;

    "m2_boxes")
        echo "--> Sending step 3: dynamic_medsam2_boxes (MedSAM2 na A100)..."
        JID_M2_BOXES=$(sbatch "${GPU_ARGS[@]}" \
            --export=ALL,MODEL=medsam2,SEED_MODE=boxes,RESULTS_DIR=results_medsam2_boxes,SEED_FRAMES=0,250,499 \
            --job-name=seg4d_m2_boxes \
            "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
        echo "    Submitted dynamic_medsam2_boxes: job ${JID_M2_BOXES}"
        
        echo "--> Planning to continue the script execution after the job  ${JID_M2_BOXES} finishes..."
        sbatch --partition=cpu --dependency=afterok:${JID_M2_BOXES} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh m2_reslice \"${DATA_DIR}\"" > /dev/null
        ;;

    "m2_reslice")
        echo "--> Sending step 4: dynamic_medsam2_reslice (MedSAM2 reslice na A100)..."
        JID_M2_RESLICE=$(sbatch "${GPU_ARGS[@]}" \
            --export=ALL,MODEL=medsam2,SEED_MODE=reslice,RESULTS_DIR=results_medsam2_reslice \
            --job-name=seg4d_m2_reslice \
            "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
        echo "    Submitted dynamic_medsam2_reslice: job ${JID_M2_RESLICE}"
        
        echo "--> Planning to final comparison after the job ${JID_M2_RESLICE} finishes..."
        sbatch --partition=cpu --dependency=afterok:${JID_M2_RESLICE} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh compare \"${DATA_DIR}\"" > /dev/null
        ;;

    "compare")
        echo "--> Sending step 5: Final results comparison (CPU job)..."
        JID_COMPARE=$(sbatch --partition=cpu "${SCRIPT_DIR}/job_compare.sh" | get_jid)
        echo "    Submitted compare: job ${JID_COMPARE}"
        echo ""
        echo "========================================================"
        echo " All steps finished succesfully!"
        echo "========================================================"
        ;;

    *)
        echo "Error: Unknown step ${STEP}."
        exit 1
        ;;
esac


# #!/bin/bash
# # ============================================================================
# # submit_benchmark.sh — submit the full benchmark pipeline as a SLURM job chain
# #
# # Usage:
# #   bash slurm/submit_benchmark.sh [--dry-run]
# #
# # Jobs submitted (with --dependency=afterok so each waits for the previous):
# #
# #   1. convert      DICOM -> NIfTI (CPU)
# #   2. volumetric   TotalSegmentator 3D+t (GPU)
# #   3a. dynamic     SAM3        boxes   -> results_sam3
# #   3b. dynamic     MedSAM2     boxes   -> results_medsam2_boxes
# #   3c. dynamic     MedSAM2     reslice -> results_medsam2_reslice
# #      (3b and 3c run in parallel after step 2)
# #   4. compare      compare_results.py (CPU, runs after all 3x)
# #
# # Prerequisites:
# #   - cluster.env edited with your paths and HF_TOKEN
# #   - seed_boxes.json already placed in DATA_DIR  (create it locally first,
# #     see slurm/README.md "Interactive seeds" section)
# #   - Singularity container built and at $CONTAINER
# #   - MedSAM2 checkpoint at $CHECKPOINTS_DIR
# # ============================================================================

# # ============================================================================
# # submit_benchmark.sh 
# # ============================================================================

# set -euo pipefail
# SCRIPT_DIR="/msc/home/q79vkrob/ai_segmentation/seg4d/slurm"
# source "${SCRIPT_DIR}/cluster.env"

# # says which step to do first
# STEP="${1:-volumetric}"
# DATA_DIR="${2:-$DATA_DIR}"
# export DATA_DIR

# GPU_ARGS=(--partition=gpu --qos=gpu --gres=gpu:1)

# mkdir -p "${SCRIPT_DIR}/../logs"

# get_jid() {
#     awk '{print $NF}'
# }

# echo "========================================================"
# echo " seg4d benchmark — (Step: ${STEP})"
# echo "========================================================"
# echo "  Container    : ${CONTAINER}"
# echo "  Data dir     : ${DATA_DIR}"
# echo ""

# case "${STEP}" in

#     "volumetric")
#         echo "--> Sending step 1: volumetric (TotalSegmentator na A100)..."
#         JID_VOLUMETRIC=$(sbatch "${GPU_ARGS[@]}" "${SCRIPT_DIR}/job_volumetric.sh" | get_jid)
#         echo "    Submitted volumetric: job ${JID_VOLUMETRIC}"
        
#         echo "--> Planning to continue the script execution after the job ${JID_VOLUMETRIC} finishes ..."
#         sbatch --partition=cpu --dependency=afterok:${JID_VOLUMETRIC} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh sam3" > /dev/null
#         ;;

#     "sam3")
#         echo "--> Sending step 2: dynamic_sam3 (SAM3 na A100)..."
#         JID_SAM3=$(sbatch "${GPU_ARGS[@]}" \
#             --export=ALL,MODEL=sam3,SEED_MODE=boxes,RESULTS_DIR=results_sam3 \
#             --job-name=seg4d_sam3 \
#             "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
#         echo "    Submitted dynamic_sam3: job ${JID_SAM3}"
        
#         echo "--> Planning to continue the script execution after the job ${JID_SAM3}  finishes..."
#         sbatch --partition=cpu --dependency=afterok:${JID_SAM3} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh m2_boxes" > /dev/null
#         ;;

#     "m2_boxes")
#         echo "--> Sending step 3: dynamic_medsam2_boxes (MedSAM2 na A100)..."
#         JID_M2_BOXES=$(sbatch "${GPU_ARGS[@]}" \
#             --export=ALL,MODEL=medsam2,SEED_MODE=boxes,RESULTS_DIR=results_medsam2_boxes,SEED_FRAMES=0,250,499 \
#             --job-name=seg4d_m2_boxes \
#             "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
#         echo "    Submitted dynamic_medsam2_boxes: job ${JID_M2_BOXES}"
        
#         echo "--> Planning to continue the script execution after the job  ${JID_M2_BOXES} finishes..."
#         sbatch --partition=cpu --dependency=afterok:${JID_M2_BOXES} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh m2_reslice" > /dev/null
#         ;;

#     "m2_reslice")
#         echo "--> Sending step 4: dynamic_medsam2_reslice (MedSAM2 reslice na A100)..."
#         JID_M2_RESLICE=$(sbatch "${GPU_ARGS[@]}" \
#             --export=ALL,MODEL=medsam2,SEED_MODE=reslice,RESULTS_DIR=results_medsam2_reslice \
#             --job-name=seg4d_m2_reslice \
#             "${SCRIPT_DIR}/job_dynamic.sh" | get_jid)
#         echo "    Submitted dynamic_medsam2_reslice: job ${JID_M2_RESLICE}"
        
#         echo "--> Planning to final comparison after the job ${JID_M2_RESLICE} finishes..."
#         sbatch --partition=cpu --dependency=afterok:${JID_M2_RESLICE} --job-name=seg4d_next --wrap="bash ${SCRIPT_DIR}/submit_benchmark.sh compare" > /dev/null
#         ;;

#     "compare")
#         echo "--> Sending step 5: Final results comparison (CPU job)..."
#         JID_COMPARE=$(sbatch --partition=cpu "${SCRIPT_DIR}/job_compare.sh" | get_jid)
#         echo "    Submitted compare: job ${JID_COMPARE}"
#         echo ""
#         echo "========================================================"
#         echo " All steps finished succesfully!"
#         echo "========================================================"
#         ;;

#     *)
#         echo "Error: Unknown step ${STEP}."
#         exit 1
#         ;;
# esac
