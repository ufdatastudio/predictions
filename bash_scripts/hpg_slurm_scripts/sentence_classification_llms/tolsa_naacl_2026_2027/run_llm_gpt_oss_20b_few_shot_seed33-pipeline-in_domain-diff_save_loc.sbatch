#!/bin/bash
#SBATCH --job-name=llm_gpt_oss_20b_few_s33
#SBATCH --output=logs/llm_pipeline/logs_%x_%j.out
#SBATCH --error=logs/llm_pipeline/logs_%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=[dj.brinkley@ufl.edu](mailto:dj.brinkley@ufl.edu)

set -euo pipefail

# Submit this job from sentence_classification_llms.

cd ../../../../prediction_classification_experiments-v2

source /orange/ufdatastudios/dj.brinkley/predictions/.venv/bin/activate

# Original experiment: use its Seed 33 data and few-shot examples.

EXPERIMENT="tolsa_naacl_2026_2027-final"
BASE_RESULTS="../data/classification_results/naacl_2026_submission/${EXPERIMENT}"

# Separate experiment root to prevent checkpoint and metric collisions.

PARALLEL_EXPERIMENT="tolsa_naacl_2026_2027-final-gpt20b-fewshot-seed33-parallel"
PARALLEL_RESULTS="../data/classification_results/naacl_2026_submission/${PARALLEL_EXPERIMENT}"

MODEL_NAME="gpt-oss-20b"
PROMPT_TYPE="few-shot"
LABEL_COLUMN="Ground Truth"
SEED=33

SOURCE_SEED_DIR="${BASE_RESULTS}/seed${SEED}/in_domain"
OUTPUT_SEED_DIR="${PARALLEL_RESULTS}/seed${SEED}/in_domain"

SOURCE_DATASET="${SOURCE_SEED_DIR}/splits/x_y_test_set.csv"
DATASET="${OUTPUT_SEED_DIR}/splits/x_y_test_set.csv"
FEW_SHOT_SAMPLES="${SOURCE_SEED_DIR}/llm/few-shot.csv"

echo "============================================================"
echo "Model: $MODEL_NAME"
echo "Prompt: $PROMPT_TYPE"
echo "Seed: $SEED"
echo "Split: test"
echo "Original experiment: $EXPERIMENT"
echo "Parallel experiment: $PARALLEL_EXPERIMENT"
echo "Output dataset path: $DATASET"
echo "============================================================"

# Validate the original inputs.

if [[ ! -f "${SOURCE_DATASET}" ]]; then
echo "ERROR: Source dataset not found: ${SOURCE_DATASET}" >&2
exit 1
fi

if [[ ! -f "${FEW_SHOT_SAMPLES}" ]]; then
echo "ERROR: Few-shot samples not found: ${FEW_SHOT_SAMPLES}" >&2
exit 1
fi

# Create an independent copy of the test split.

# Keep an existing copy so a resumed run uses the same input file.

mkdir -p "$(dirname "${DATASET}")"

if [[ ! -f "${DATASET}" ]]; then
cp "${SOURCE_DATASET}" "${DATASET}"
echo "Copied Seed ${SEED} test split to the parallel experiment."
else
echo "Using existing parallel test split: ${DATASET}"
fi

# Run only Seed 33. llm-experiment.py derives its output directory

# from DATASET, so checkpoints and metrics go under PARALLEL_EXPERIMENT.

python llm-experiment.py 
--model_name "${MODEL_NAME}" 
--test_dataset "${DATASET}" 
--label_column "${LABEL_COLUMN}" 
--seed "${SEED}" 
--prompt_type "${PROMPT_TYPE}" 
--few_shot_samples "${FEW_SHOT_SAMPLES}"

echo "Seed ${SEED} few-shot test run completed for ${MODEL_NAME}."

