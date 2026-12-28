#SBATCH --job-name=llm_llama_cot_s33
#SBATCH --output=logs/llm_pipeline/logs_%x_%j.out
#SBATCH --error=logs/llm_pipeline/logs_%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=dj.brinkley@ufl.edu

set -euo pipefail

# Submit this job from sentence_classification_llms.
cd ../../../../prediction_classification_experiments-v2

source /orange/ufdatastudios/dj.brinkley/predictions/.venv/bin/activate

# Original experiment provides Seed 33 test data.
EXPERIMENT="tolsa_naacl_2026_2027-final"
BASE_RESULTS="../data/classification_results/naacl_2026_submission/${EXPERIMENT}"

# Isolate all Seed 33 outputs from the running Seed 7 job.
PARALLEL_EXPERIMENT="tolsa_naacl_2026_2027-final-llama-cot-seed33-parallel"
PARALLEL_RESULTS="../data/classification_results/naacl_2026_submission/${PARALLEL_EXPERIMENT}"

MODEL_NAME="llama-3.3-70b-instruct"
PROMPT_TYPE="chain-of-thought"
LABEL_COLUMN="Ground Truth"
SEED=33

SOURCE_SEED_DIR="${BASE_RESULTS}/seed${SEED}/in_domain"
OUTPUT_SEED_DIR="${PARALLEL_RESULTS}/seed${SEED}/in_domain"

SOURCE_DATASET="${SOURCE_SEED_DIR}/splits/x_y_test_set.csv"
DATASET="${OUTPUT_SEED_DIR}/splits/x_y_test_set.csv"

echo "============================================================"
echo "Model: ${MODEL_NAME}"
echo "Prompt: ${PROMPT_TYPE}"
echo "Seed: ${SEED}"
echo "Split: test"
echo "Output experiment: ${PARALLEL_EXPERIMENT}"
echo "Output dataset: ${DATASET}"
echo "============================================================"

# Validate the original test split.
if [[ ! -f "${SOURCE_DATASET}" ]]; then
    echo "ERROR: Source test split not found: ${SOURCE_DATASET}" >&2
    exit 1
fi

# Copy the test split into the isolated experiment.
# Preserve an existing copy to keep resumed runs consistent.
mkdir -p "$(dirname "${DATASET}")"

if [[ ! -f "${DATASET}" ]]; then
    cp "${SOURCE_DATASET}" "${DATASET}"
    echo "Copied Seed ${SEED} test split to isolated experiment."
else
    echo "Using existing isolated test split: ${DATASET}"
fi

# Run only Seed 33 test. Output paths derive from DATASET.
python llm-experiment.py \
    --model_name "${MODEL_NAME}" \
    --test_dataset "${DATASET}" \
    --label_column "${LABEL_COLUMN}" \
    --seed "${SEED}" \
    --prompt_type "${PROMPT_TYPE}"

echo "Seed ${SEED} CoT test run completed for ${MODEL_NAME}."
