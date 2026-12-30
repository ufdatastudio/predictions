# tolsa_bert_inference.py

import os
import sys
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# Get the directory containing this script.
script_dir = os.path.dirname(os.path.abspath(__file__))

# Add the parent directory for shared project modules.
sys.path.append(os.path.join(script_dir, "../"))

from data_processing import DataProcessing


REPO_ID = "djbrinkley97/tolsa-bert"
BATCH_SIZE = 16
MAX_LENGTH = 512


def load_dataset(
    dataset_path,
    text_column="Base Sentence",
    label_column=None,
    sample_size=None,
    seed=None,
):
    """Load a CSV dataset, optionally sample rows, and validate columns."""

    print("\n" + "=" * 40)
    print("LOAD DATASET")
    print("=" * 40)

    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = DataProcessing.load_from_file(
        path=dataset_path,
        file_type="csv",
        sep=",",
        encoding="utf-8",
    )

    # ============================================================
    # VALIDATE REQUIRED COLUMNS
    # ============================================================

    if text_column not in df.columns:
        raise ValueError(
            f"Text column '{text_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if label_column and label_column not in df.columns:
        raise ValueError(
            f"Label column '{label_column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # ============================================================
    # OPTIONAL RANDOM SAMPLING
    # ============================================================

    if sample_size is not None:

        if sample_size < 1 or sample_size > len(df):
            raise ValueError(
                f"sample_size must be between 1 and {len(df)}."
            )

        print(f"\nSampling {sample_size} rows using seed {seed}...")

        df = df.sample(
            n=sample_size,
            random_state=seed,
        ).reset_index(drop=True)

    # ============================================================
    # VALIDATE TEXT
    # ============================================================

    if df[text_column].isna().any():
        raise ValueError(
            f"Missing values found in text column '{text_column}'."
        )

    if not df[text_column].map(
        lambda x: isinstance(x, str)
    ).all():
        raise ValueError(
            f"Non-string values found in text column '{text_column}'."
        )

    # ============================================================
    # VALIDATE LABELS
    # ============================================================

    if label_column:

        labels = pd.to_numeric(
            df[label_column],
            errors="coerce",
        )

        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValueError(
                f"Label column '{label_column}' must contain only 0 and 1."
            )

        df[label_column] = labels.astype(int)

    df = df.reset_index(drop=True)

    print(f"Dataset path: {dataset_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nPreview:\n{df.head(7)}\n")
    print(f"\nPreview:\n{df.tail(7)}\n")

    if label_column:
        print(
            f"Label distribution:\n"
            f"{df[label_column].value_counts()}\n"
        )

    return df


def get_device():
    """Select the available inference device."""

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_model(repo_id, seed, device):
    """Load the seed-specific TOLSA-BERT tokenizer and model."""

    print("\n" + "=" * 40)
    print(f"LOAD TOLSA-BERT: SEED {seed}")
    print("=" * 40)

    subfolder = f"seed{seed}"

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        subfolder=subfolder,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        repo_id,
        subfolder=subfolder,
    )

    if model.config.num_labels != 2:
        raise ValueError(
            f"Expected a binary classifier, found "
            f"{model.config.num_labels} labels."
        )

    model.to(device)
    model.eval()

    print(f"Repository: {repo_id}")
    print(f"Subfolder: {subfolder}")
    print(f"Device: {device}")
    print(f"Model labels: {model.config.id2label}")

    return tokenizer, model


def run_inference_with_checkpoints(
    df,
    tokenizer,
    model,
    text_column,
    device,
    batch_size,
    max_length,
    save_directory,
    seed,
    output_name,
):
    """Run batched TOLSA-BERT inference with resumable checkpoints."""

    print("\n" + "=" * 40)
    print(f"RUN INFERENCE: SEED {seed}")
    print("=" * 40)

    os.makedirs(save_directory, exist_ok=True)

    checkpoint_prefix = f"checkpoint_{output_name}_seed{seed}"

    checkpoint_file = os.path.join(
        save_directory,
        f"{checkpoint_prefix}.csv",
    )

    checkpoint_columns = [
        "original_index",
        "seed",
        "text",
        "tolsa_bert_prediction",
        "probability_class_0",
        "probability_class_1",
    ]

    working_df = df.reset_index(drop=True).copy()

    working_df["original_index"] = np.arange(
        len(working_df)
    )

    completed_df = pd.DataFrame(
        columns=checkpoint_columns
    )

    # ============================================================
    # RESUME FROM EXISTING CHECKPOINT
    # ============================================================

    if os.path.exists(checkpoint_file):

        print(f"\nFound checkpoint: {checkpoint_file}")

        completed_df = DataProcessing.load_from_file(
            path=checkpoint_file,
            file_type="csv",
            sep=",",
            encoding="utf-8",
        )

        missing_columns = (
            set(checkpoint_columns)
            - set(completed_df.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Checkpoint missing columns: "
                f"{sorted(missing_columns)}"
            )

        if not completed_df.empty:

            numeric_columns = [
                "original_index",
                "seed",
                "tolsa_bert_prediction",
                "probability_class_0",
                "probability_class_1",
            ]

            for column in numeric_columns:
                completed_df[column] = pd.to_numeric(
                    completed_df[column],
                    errors="coerce",
                )

            valid_mask = (
                completed_df["original_index"].notna()
                & completed_df["seed"].eq(seed)
                & completed_df["tolsa_bert_prediction"].isin([0, 1])
                & completed_df["probability_class_0"].between(0, 1)
                & completed_df["probability_class_1"].between(0, 1)
            )

            completed_df = completed_df.loc[
                valid_mask
            ].copy()

            completed_df = completed_df[
                completed_df["original_index"]
                .between(0, len(working_df) - 1)
            ].copy()

            completed_df = completed_df[
                completed_df["original_index"]
                .mod(1).eq(0)
            ].copy()

            completed_df["original_index"] = (
                completed_df["original_index"].astype(int)
            )

            completed_df = completed_df.drop_duplicates(
                subset=["original_index"],
                keep="last",
            )

            expected_text = working_df.set_index(
                "original_index"
            )[text_column]

            matching_text = (
                completed_df["text"]
                .astype(str)
                .to_numpy()
                ==
                completed_df["original_index"]
                .map(expected_text)
                .astype(str)
                .to_numpy()
            )

            if not matching_text.all():
                raise ValueError(
                    "Checkpoint text does not match the current dataset. "
                    "Use a new output directory or output name."
                )

        print(f"Completed rows: {len(completed_df)}")

    # ============================================================
    # DETERMINE REMAINING ROWS
    # ============================================================

    completed_indices = set(
        completed_df["original_index"]
        .astype(int)
        .tolist()
    )

    remaining_df = working_df[
        ~working_df["original_index"].isin(completed_indices)
    ].copy()

    print(f"Total rows: {len(working_df)}")
    print(f"Rows remaining: {len(remaining_df)}")
    print(f"Batch size: {batch_size}")
    print(f"Maximum token length: {max_length}")

    # ============================================================
    # BATCH INFERENCE
    # ============================================================

    for start in tqdm(
        range(0, len(remaining_df), batch_size),
        desc=f"TOLSA-BERT seed {seed}",
    ):

        batch_df = remaining_df.iloc[
            start:start + batch_size
        ]

        texts = batch_df[text_column].tolist()

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=-1,
            )

        probabilities = probabilities.cpu().numpy()
        predictions = predictions.cpu().numpy()

        batch_results = pd.DataFrame({
            "original_index": batch_df[
                "original_index"
            ].to_numpy(),
            "seed": seed,
            "text": texts,
            "tolsa_bert_prediction": predictions.astype(int),
            "probability_class_0": probabilities[:, 0],
            "probability_class_1": probabilities[:, 1],
        })

        # Save each completed batch to the checkpoint.
        DataProcessing.save_to_file(
            data=batch_results,
            path=save_directory,
            prefix=checkpoint_prefix,
            save_file_type="csv",
            include_version=False,
            append=True,
        )

        completed_df = DataProcessing.concat_dfs(
            [completed_df, batch_results]
        )

    # ============================================================
    # RECONSTRUCT COMPLETED PREDICTIONS
    # ============================================================

    completed_df = (
        completed_df
        .drop_duplicates(
            subset=["original_index"],
            keep="last",
        )
        .sort_values("original_index")
        .reset_index(drop=True)
    )

    if len(completed_df) != len(working_df):
        raise ValueError(
            f"Inference incomplete: "
            f"{len(completed_df)}/{len(working_df)} rows."
        )

    print(
        f"\nInference complete: "
        f"{len(completed_df)} rows"
    )

    return completed_df, checkpoint_file


def create_results_dataframe(df, predictions_df, seed):
    """Combine original dataset columns with TOLSA-BERT predictions."""

    print("\n" + "=" * 40)
    print("CREATE RESULTS DATAFRAME")
    print("=" * 40)

    results_df = df.reset_index(drop=True).copy()

    results_df["seed"] = seed

    predictions_df = predictions_df.sort_values(
        "original_index"
    )

    expected_indices = np.arange(
        len(results_df)
    )

    if not np.array_equal(
        predictions_df["original_index"].to_numpy(dtype=int),
        expected_indices,
    ):
        raise ValueError(
            "Prediction indices do not match dataset rows."
        )

    results_df["tolsa_bert_prediction"] = (
        predictions_df["tolsa_bert_prediction"]
        .to_numpy(dtype=int)
    )

    results_df["probability_class_0"] = (
        predictions_df["probability_class_0"]
        .to_numpy(dtype=float)
    )

    results_df["probability_class_1"] = (
        predictions_df["probability_class_1"]
        .to_numpy(dtype=float)
    )

    print(f"Final shape: {results_df.shape}")
    print(f"\nPreview:\n{results_df.head(7)}\n")

    return results_df


def evaluate_models(
    results_df,
    label_column,
    save_directory,
    seed,
):
    """Evaluate TOLSA-BERT predictions and save classification metrics."""

    print("\n" + "=" * 40)
    print(f"EVALUATION RESULTS: SEED {seed}")
    print("=" * 40)

    actual_labels = (
        results_df[label_column]
        .astype(int)
        .to_numpy()
    )

    predictions = (
        results_df["tolsa_bert_prediction"]
        .astype(int)
        .to_numpy()
    )

    probabilities = (
        results_df["probability_class_1"]
        .astype(float)
        .to_numpy()
    )

    eval_report = classification_report(
        actual_labels,
        predictions,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )

    confusion_mat = confusion_matrix(
        actual_labels,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = confusion_mat.ravel()

    # ============================================================
    # ROC-AUC AND PR-AUC
    # ============================================================

    if len(np.unique(actual_labels)) == 2:

        roc_auc = roc_auc_score(
            actual_labels,
            probabilities,
        )

        pr_auc = average_precision_score(
            actual_labels,
            probabilities,
        )

    else:
        roc_auc = np.nan
        pr_auc = np.nan

    # ============================================================
    # BUILD METRICS SUMMARY
    # ============================================================

    metrics_row = {
        "seed": seed,
        "model": "tolsa-bert",
        "train_accuracy": None,
        "val_accuracy": None,
        "test_accuracy": accuracy_score(
            actual_labels,
            predictions,
        ),
        "precision_class_0": eval_report["0"]["precision"],
        "precision_class_1": eval_report["1"]["precision"],
        "recall_class_0": eval_report["0"]["recall"],
        "recall_class_1": eval_report["1"]["recall"],
        "f1_class_0": eval_report["0"]["f1-score"],
        "f1_class_1": eval_report["1"]["f1-score"],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

    metrics_summary_df = pd.DataFrame(
        [metrics_row]
    )

    # ============================================================
    # SAVE METRICS SUMMARY
    # ============================================================

    DataProcessing.save_to_file(
        data=metrics_summary_df,
        path=save_directory,
        prefix="bert_metrics_summary",
        save_file_type="csv",
        include_version=False,
    )

    metrics_path = os.path.join(
        save_directory,
        "bert_metrics_summary.csv",
    )

    # ============================================================
    # SAVE CONFUSION MATRIX
    # ============================================================

    confusion_df = pd.DataFrame(
        confusion_mat,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )

    confusion_df = (
        confusion_df
        .reset_index()
        .rename(columns={"index": "actual_label"})
    )

    DataProcessing.save_to_file(
        data=confusion_df,
        path=save_directory,
        prefix="bert_confusion_matrix",
        save_file_type="csv",
        include_version=False,
    )

    confusion_path = os.path.join(
        save_directory,
        "bert_confusion_matrix.csv",
    )

    print(f"Confusion Matrix:\n{confusion_mat}\n")
    print(metrics_summary_df.to_string(index=False))

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {confusion_path}")

    return metrics_summary_df


def create_experiment_log(
    args,
    seed,
    device,
    dataset_size,
    save_directory,
):
    """Save a human-readable inference experiment log."""

    log_lines = [
        "=" * 40,
        "TOLSA-BERT INFERENCE EXPERIMENT LOG",
        "=" * 40,
        f"Timestamp:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Repository:      {args.repo_id}",
        f"Seed:            {seed}",
        f"Device:          {device}",
        "",
        "--- Dataset ---",
        f"Dataset:         {args.dataset}",
        f"Dataset Size:    {dataset_size}",
        f"Sample Size:     {args.sample_size or 'Full dataset'}",
        f"Sampling Seed:   {args.seed[0]}",
        f"Text Column:     {args.text_column}",
        f"Label Column:    {args.label_column or 'N/A'}",
        "",
        "--- Inference ---",
        f"Batch Size:      {args.batch_size}",
        f"Max Length:      {args.max_length}",
        "",
        "--- Output ---",
        f"Output Name:     {args.output_name}",
        f"Save Directory:  {save_directory}",
        "=" * 40,
    ]

    log_path = os.path.join(
        save_directory,
        "experiment_log.txt",
    )

    with open(log_path, "w", encoding="utf-8") as file:
        file.write("\n".join(log_lines))

    print(f"Saved experiment log: {log_path}")


if __name__ == "__main__":
    """
    Example:

    uv run --active python tolsa_bert_inference.py \
        --dataset ../data/Biblical/prophecies/Biblical_prophecies.csv \
        --seed 3 \
        --text_column "text" \
        --output_dir ../data/tolsa/inference \
        --output_name biblical_prophecies \
        --sample_size 100

    uv run --active python tolsa_bert_inference.py \
        --dataset ../data/xiulin_yang_dr.liu_homegirl/data/parallel10/EN/train/EN.csv \
        --seed 3 \
        --text_column "Text Document" \
        --output_dir ../data/tolsa/inference \
        --output_name parallel10 \
        --sample_size 100

        
    """

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    parser = argparse.ArgumentParser(
        description="Run inference using trained TOLSA-BERT models."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the CSV dataset.",
    )

    parser.add_argument(
        "--repo_id",
        default=REPO_ID,
        help="Hugging Face model repository.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[3, 7, 33],
        choices=[3, 7, 33],
        help="TOLSA-BERT model seeds.",
    )

    parser.add_argument(
        "--text_column",
        default="Base Sentence",
        help="Column containing sentences.",
    )

    parser.add_argument(
        "--label_column",
        default=None,
        help="Ground-truth column, if available.",
    )

    parser.add_argument(
        "--output_dir",
        default="tolsa_bert_inference_results",
        help="Directory for inference results.",
    )

    parser.add_argument(
        "--output_name",
        required=True,
        help="Output filename without the .csv extension.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Inference batch size.",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=MAX_LENGTH,
        help="Maximum token length.",
    )

    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Number of randomly sampled rows. Default: full dataset.",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1.")

    if not 1 <= args.max_length <= 512:
        parser.error("--max_length must be between 1 and 512.")

    if not args.output_name.strip():
        parser.error("--output_name cannot be empty.")

    if (
        os.path.basename(args.output_name) != args.output_name
        or args.output_name in {".", ".."}
    ):
        parser.error("--output_name must be a filename, not a path.")

    if args.output_name.lower().endswith(".csv"):
        args.output_name = args.output_name[:-4]

    # ============================================================
    # 2. EXPERIMENT SETUP
    # ============================================================

    device = get_device()

    experiment_path = os.path.join(args.output_dir, args.output_name)
    experiment_dir = os.path.abspath(experiment_path)

    os.makedirs(
        experiment_dir,
        exist_ok=True,
    )

    print("\n" + "=" * 40)
    print("TOLSA-BERT INFERENCE PIPELINE")
    print("=" * 40)

    print(f"Repository: {args.repo_id}")
    print(f"Seeds: {args.seed}")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Output name: {args.output_name}")
    print(f"Output directory: {experiment_dir}")

    # ============================================================
    # 3. LOAD DATASET
    # ============================================================

    df = load_dataset(
        dataset_path=args.dataset,
        text_column=args.text_column,
        label_column=args.label_column,
        sample_size=args.sample_size,
        seed=args.seed[0],
    )

    # ============================================================
    # 4. LOAD MODELS AND RUN INFERENCE
    # ============================================================

    for seed in args.seed:

        seed_dir = os.path.join(
            experiment_dir,
            f"seed{seed}",
        )

        os.makedirs(
            seed_dir,
            exist_ok=True,
        )

        print("\n" + "=" * 40)
        print(f"PROCESSING SEED {seed}")
        print("=" * 40)

        tokenizer, model = load_model(
            repo_id=args.repo_id,
            seed=seed,
            device=device,
        )

        predictions_df, checkpoint_file = run_inference_with_checkpoints(
            df=df,
            tokenizer=tokenizer,
            model=model,
            text_column=args.text_column,
            device=device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            save_directory=seed_dir,
            seed=seed,
            output_name=args.output_name,
        )

        # ========================================================
        # 5. CREATE RESULTS DATAFRAME
        # ========================================================

        results_df = create_results_dataframe(
            df=df,
            predictions_df=predictions_df,
            seed=seed,
        )

        # ========================================================
        # 6. SAVE PREDICTIONS
        # ========================================================

        DataProcessing.save_to_file(
            data=results_df,
            path=seed_dir,
            prefix=args.output_name,
            save_file_type="csv",
            include_version=False,
        )

        results_path = os.path.join(
            seed_dir,
            f"{args.output_name}.csv",
        )

        print(f"Saved predictions: {results_path}")

        # ========================================================
        # 7. EVALUATE MODEL (IF LABELS EXIST)
        # ========================================================

        if args.label_column:

            evaluate_models(
                results_df=results_df,
                label_column=args.label_column,
                save_directory=seed_dir,
                seed=seed,
            )

        # ========================================================
        # 8. SAVE EXPERIMENT LOG
        # ========================================================

        create_experiment_log(
            args=args,
            seed=seed,
            device=device,
            dataset_size=len(df),
            save_directory=seed_dir,
        )

        # ========================================================
        # 9. CLEAN UP CHECKPOINT
        # ========================================================

        if os.path.exists(checkpoint_file):

            os.remove(checkpoint_file)

            print(
                "Removed completed inference checkpoint."
            )

        del model
        del tokenizer

        if device.type == "mps":
            torch.mps.empty_cache()

    # ============================================================
    # 10. COMPLETE
    # ============================================================

    print("\n" + "=" * 40)
    print("PIPELINE COMPLETE")
    print("=" * 40)

    print(f"Dataset: {args.dataset}")
    print(f"Seeds: {args.seed}")
    print(f"Device: {device}")
    print(f"Output name: {args.output_name}")
    print(f"Results saved to: {experiment_dir}")