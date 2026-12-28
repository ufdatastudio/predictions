#!/bin/bash
#SBATCH --job-name=tolsa_to_speech
#SBATCH --output=logs_%x_%j.out
#SBATCH --error=logs_%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=dj.brinkley@ufl.edu

set -euo pipefail

# Activate Python environment
source /orange/ufdatastudios/dj.brinkley/predictions/.venv/bin/activate

# Navigate to script directory
cd /orange/ufdatastudios/dj.brinkley/predictions/script_experiments

# Dataset and output configuration
TEXT_DATASET_PATH="../data/tolsa/retrieval/tolsa_naacl_2026_2027-final/tolsa_naacl_2026_2027_main_columns_v1.csv"
TEXT_DOCUMENT_COL_NAME="Base Sentence"
SAVE_PATH="../data/tolsa/retrieval/speech"

echo "======================================"
echo "TOLSA TEXT-TO-SPEECH CONVERSION"
echo "======================================"
echo "Dataset: ${TEXT_DATASET_PATH}"
echo "Text column: ${TEXT_DOCUMENT_COL_NAME}"
echo "Save directory: ${SAVE_PATH}"
echo ""

# Execute Python script
python -u convert_tolsa_to_speech.py \
    --text_dataset_path "${TEXT_DATASET_PATH}" \
    --text_document_col_name "${TEXT_DOCUMENT_COL_NAME}" \
    --save_path "${SAVE_PATH}"

echo ""
echo "======================================"
echo "SLURM JOB COMPLETED SUCCESSFULLY"
echo "======================================"