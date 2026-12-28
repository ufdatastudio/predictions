#!/usr/bin/env bash
# Run with: chmod +x run_Biblical_prophecies_llama_zero_shot.sh
# bash run_Biblical_prophecies_llama_zero_shot.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../../properties_extraction_experiments"
set -a
source ../.env
set +a

python3 -c 'import os; print("API_KEY is set" if os.getenv("API_KEY") else "API_KEY is missing or empty")'

DATASET_PATH="$(pwd)/../data/Biblical_prophecies/Biblical_prophecies.csv"
MODEL_NAME="llama-3.3-70b-instruct"
PROMPT_TYPE="zero-shot"
SEEDS=(3 7 33)

if [[ ! -r "$DATASET_PATH" ]]; then
    printf 'Cannot read dataset: %s\n' "$DATASET_PATH" >&2
    exit 1
fi

START_TIME="$(date +%s)"

printf 'Biblical Prophecies — TOLSA Tag Extraction\n'
printf 'Dataset: %s\nText column: text\nModel: %s\nPrompt: %s\nSeeds: %s\n' \
    "$DATASET_PATH" "$MODEL_NAME" "$PROMPT_TYPE" "${SEEDS[*]}"
printf 'Started: %s\n' "$(date)"

for seed in "${SEEDS[@]}"; do
    printf '\n--- Running seed %s ---\n' "$seed"
    python3 -u llm-experiment.py \
        --dataset_path "$DATASET_PATH" \
        --text_column text \
        --model_name "$MODEL_NAME" \
        --task_name extraction \
        --prompt_type "$PROMPT_TYPE" \
        --seed "$seed"
done

ELAPSED=$(( $(date +%s) - START_TIME ))
printf '\nBiblical prophecy tag extraction complete.\n'
printf 'Finished: %s\n' "$(date)"
printf 'Elapsed: %dh %02dm %02ds\n' \
    "$((ELAPSED / 3600))" "$((ELAPSED % 3600 / 60))" "$((ELAPSED % 60))"