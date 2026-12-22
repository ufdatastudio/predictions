```bash
#!/bin/bash
#SBATCH --job-name=llm_gpt_oss_120b_cot
#SBATCH --output=logs/llm_pipeline_spacy_large/logs_%x_%j.out
#SBATCH --error=logs/llm_pipeline_spacy_large/logs_%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=dj.brinkley@ufl.edu

set -e

# Create log directory before starting the pipeline.
mkdir -p logs/llm_pipeline_spacy_large

# Move from sentence_classification_llms to prediction_classification_experiments-v2.
cd ../../../../prediction_classification_experiments-v2

source /orange/ufdatastudios/dj.brinkley/predictions/.venv/bin/activate

EXPERIMENT="tolsa_naacl_2026_2027-final"
BASE_RESULTS="../data/classification_results/naacl_2026_submission/${EXPERIMENT}"

# LLM configuration
MODEL_NAME="gpt-oss-120b"
PROMPT_TYPE="chain-of-thought"

echo "============================================================"
echo "Starting LLM Pipeline (In-Domain): ${MODEL_NAME}"
echo "============================================================"
echo "Experiment: ${EXPERIMENT}"
echo "Prompt Type: ${PROMPT_TYPE}"
echo "Seeds: 3, 7, 33"
echo "Splits: validation and test"
echo ""

# Run validation and test splits for each seed.
for SEED in 3 7 33; do

    SPLIT_DIR="${BASE_RESULTS}/seed${SEED}/in_domain/splits"

    echo ""
    echo "############################################################"
    echo "SEED: ${SEED}"
    echo "############################################################"

    for SPLIT in val test; do

        DATASET="${SPLIT_DIR}/x_y_${SPLIT}_set.csv"

        echo ""
        echo "============================================================"
        echo "SEED: ${SEED} | SPLIT: ${SPLIT}"
        echo "============================================================"
        echo "Dataset: ${DATASET}"

        if [[ ! -f "${DATASET}" ]]; then
            echo "ERROR: Dataset not found: ${DATASET}"
            exit 1
        fi

        python llm-experiment.py \
            --model_name "${MODEL_NAME}" \
            --test_dataset "${DATASET}" \
            --label_column 'Ground Truth' \
            --seed "${SEED}" \
            --prompt_type "${PROMPT_TYPE}"

    done
done

echo ""
echo "======================================"
echo "PIPELINE COMPLETE"
echo "======================================"
echo "Model: ${MODEL_NAME}"
echo "Prompt Type: ${PROMPT_TYPE}"
echo "Seeds completed: 3, 7, 33"
echo "Splits completed: validation and test"
echo "Total runs: 6"
echo ""
```
