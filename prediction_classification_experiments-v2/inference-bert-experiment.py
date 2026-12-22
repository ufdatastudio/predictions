# Run a fine-tuned BERT binary classifier in inference mode.
# Loads a model saved by finetune-bert-presplit.py (weights + tokenizer + label maps),
# predicts on a CSV, and (if the CSV has a label column) also evaluates.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import argparse

import numpy as np
import pandas as pd
import torch

from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

for p in (script_dir, project_dir):
    if p not in sys.path:
        sys.path.append(p)

from data_processing import DataProcessing
from metrics import EvaluationMetric


# ============================================================
# HELPERS
# ============================================================

def resolve_path(base_data_path, file_path):
    """Return absolute path, checking current directory first before base_data_path."""
    if os.path.isabs(file_path):
        return file_path
    if os.path.exists(file_path):
        return os.path.abspath(file_path)
    return os.path.join(base_data_path, file_path)


def get_device():
    """Pick the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_input_dataset(base_data_path, dataset_path, text_column, label_column, sample_size, seed):
    """Load a CSV, clean the text column, and keep labels optional."""
    print("\n" + "=" * 40)
    print("LOAD DATASET")
    print("=" * 40)

    data_path = resolve_path(base_data_path, dataset_path)
    print(f"Dataset path: {data_path}")

    df = DataProcessing.load_from_file(data_path, "csv", sep=",")

    if text_column not in df.columns:
        raise ValueError(
            f"Text column '{text_column}' is missing.\n"
            f"Available columns: {list(df.columns)}"
        )

    original_count = len(df)

    df = df.dropna(subset=[text_column]).copy()
    df[text_column] = df[text_column].astype(str).str.strip()
    df = df[df[text_column] != ""].copy()

    has_labels = bool(label_column) and label_column in df.columns
    if label_column and not has_labels:
        print(f"⚠️ Label column '{label_column}' not found. Running prediction only.")

    if has_labels:
        df = df.dropna(subset=[label_column]).copy()
        df[label_column] = df[label_column].astype(str).str.strip()

    if sample_size is not None:
        if sample_size > len(df):
            raise ValueError(f"sample_size={sample_size} exceeds usable rows={len(df)}.")
        df = df.sample(n=sample_size, random_state=seed)

    df = df.reset_index(drop=True)

    print(f"Original rows: {original_count}")
    print(f"Usable rows:   {len(df)}")
    print(f"Has labels:    {has_labels}")

    return df, has_labels


def load_model_and_tokenizer(model_dir, device):
    """Load the fine-tuned model in eval mode, plus its tokenizer and label maps."""
    print("\n" + "=" * 40)
    print("LOAD MODEL")
    print("=" * 40)
    print(f"Model dir: {model_dir}")
    print(f"Device:    {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    id_to_label = {int(k): v for k, v in model.config.id2label.items()}
    label_to_id = {v: int(k) for k, v in model.config.label2id.items()}

    print("Label mapping from model config:")
    for label_id, label in sorted(id_to_label.items()):
        print(f"  {label_id} -> {label}")

    if len(id_to_label) != 2:
        raise ValueError(
            f"Expected a binary model, found {len(id_to_label)} labels: {id_to_label}"
        )

    return model, tokenizer, id_to_label, label_to_id


@torch.inference_mode()
def predict(model, tokenizer, texts, device, batch_size, max_length):
    """
    Batched prediction. Texts are sorted by length so padding stays small,
    then results are put back in the original order.
    """
    print("\n" + "=" * 40)
    print("PREDICT")
    print("=" * 40)

    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]

    all_probs = []
    total = len(sorted_texts)

    for start in range(0, total, batch_size):
        batch = sorted_texts[start:start + batch_size]

        encoded = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)

        logits = model(**encoded).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)

        if device.type == "mps" and (start // batch_size) % 50 == 0:
            torch.mps.empty_cache()

        done = min(start + batch_size, total)
        if (start // batch_size) % 10 == 0 or done == total:
            print(f"  {done}/{total}")

    sorted_probs = np.concatenate(all_probs, axis=0)

    # Undo the length sort
    probabilities = np.empty_like(sorted_probs)
    probabilities[order] = sorted_probs

    y_pred = np.argmax(probabilities, axis=1)

    print(f"Predictions: {len(y_pred)}")
    print(f"Predicted class counts: {np.bincount(y_pred, minlength=2).tolist()}")

    return y_pred, probabilities


def evaluate(df, label_column, label_to_id, y_pred, probabilities, model_name, split_name):
    """Evaluate predictions against labels already in the CSV."""
    y_true_ids = df[label_column].map(label_to_id)

    unknown = df.loc[y_true_ids.isna(), label_column].unique().tolist()
    if unknown:
        print(f"⚠️ Skipping evaluation. Labels not in model mapping: {unknown}")
        print(f"   Model labels: {list(label_to_id.keys())}")
        return None, None

    y_true = y_true_ids.astype(int).to_numpy()

    print("\n" + "=" * 40)
    print(f"EVALUATE: {split_name.upper()}")
    print("=" * 40)

    eval_report = EvaluationMetric.eval_classification_report(y_true, y_pred)
    cm, tn, fp, fn, tp = EvaluationMetric.get_confusion_matrix(
        y_true, y_pred, by_category=True
    )

    positive_probs = probabilities[:, 1]
    roc_auc = EvaluationMetric.get_roc_auc(y_true, positive_probs)
    pr_auc = EvaluationMetric.get_pr_auc(y_true, positive_probs)

    print(f"Confusion Matrix:\n{cm}\n")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}\n")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score: {pr_auc:.4f}\n")

    metrics_df = pd.DataFrame([{
        "model": model_name,
        "split": split_name,
        "accuracy": eval_report.get("accuracy", None),
        "precision_class_0": eval_report.get("0", {}).get("precision", None),
        "precision_class_1": eval_report.get("1", {}).get("precision", None),
        "recall_class_0": eval_report.get("0", {}).get("recall", None),
        "recall_class_1": eval_report.get("1", {}).get("recall", None),
        "f1_class_0": eval_report.get("0", {}).get("f1-score", None),
        "f1_class_1": eval_report.get("1", {}).get("f1-score", None),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }])

    print(metrics_df)
    return metrics_df, cm


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    """
    Example:

    python bert-inference.py \
        --model_dir ../data/classification_results/.../seed3/in_domain/bert-large-cased/tolsa-bert \
        --input_file path/to/new_data.csv \
        --save_path ../data/inference_results/sentiment-on-suggestions \
        --text_column "Base Text Document" \
        --label_column "Subjunctive Mood - Suggestions Ground Truth" \
        --max_length 128 \
        --batch_size 32
    """

    print("\n" + "=" * 40)
    print("BERT INFERENCE PIPELINE")
    print("=" * 40)

    base_data_path = DataProcessing.load_base_data_path(script_dir)

    parser = argparse.ArgumentParser(
        description="Run a fine-tuned BERT binary classifier in inference mode."
    )
    parser.add_argument("--model_dir", required=True,
                        help="Directory of the saved fine-tuned model (contains config + tokenizer).")
    parser.add_argument("--input_file", required=True,
                        help="CSV to run predictions on.")
    parser.add_argument("--save_path", required=True,
                        help="Directory in which outputs are saved.")
    parser.add_argument("--text_column", default="Base Sentence",
                        help="Name of the text column to classify.")
    parser.add_argument("--label_column", default=None,
                        help="Optional label column. If present, metrics are computed.")
    parser.add_argument("--max_length", type=int, default=128,
                        help="Maximum token length (use the value used in training or lower).")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Inference batch size. Lower it if memory is tight.")
    parser.add_argument("--output_prefix", default=None,
                        help="Prefix for the saved predictions CSV. Default: derived from input file name.")
    parser.add_argument("--sample_size", type=int, default=None,
                        help="Optional random debug sample size.")
    parser.add_argument("--seed", type=int, default=300,
                        help="Seed used only for --sample_size.")

    args = parser.parse_args()

    # ---------------- Setup ----------------
    device = get_device()

    input_name = os.path.splitext(os.path.basename(args.input_file))[0]
    model_name = os.path.basename(os.path.normpath(args.model_dir))
    prefix = args.output_prefix or f"bert_predictions_{input_name}"

    output_dir = os.path.join(args.save_path, input_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # ---------------- Data + model ----------------
    df, has_labels = load_input_dataset(
        base_data_path=base_data_path,
        dataset_path=args.input_file,
        text_column=args.text_column,
        label_column=args.label_column,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    model, tokenizer, id_to_label, label_to_id = load_model_and_tokenizer(
        args.model_dir, device
    )

    # ---------------- Predict ----------------
    y_pred, probabilities = predict(
        model=model,
        tokenizer=tokenizer,
        texts=df[args.text_column].tolist(),
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    results_df = df.copy()
    results_df["BERT Predicted Label ID"] = y_pred
    results_df["BERT Predicted Label"] = [id_to_label[int(p)] for p in y_pred]
    results_df["BERT Probability Class 0"] = probabilities[:, 0]
    results_df["BERT Probability Class 1"] = probabilities[:, 1]

    DataProcessing.save_to_file(
        results_df,
        path=output_dir,
        prefix=prefix,
        save_file_type="csv",
        include_version=False,
    )
    print(f"✓ Saved predictions: {os.path.join(output_dir, prefix + '.csv')}")

    # ---------------- Optional evaluation ----------------
    if has_labels:
        metrics_df, cm = evaluate(
            df=df,
            label_column=args.label_column,
            label_to_id=label_to_id,
            y_pred=y_pred,
            probabilities=probabilities,
            model_name=model_name,
            split_name=input_name,
        )

        if metrics_df is not None:
            DataProcessing.save_to_file(
                metrics_df,
                path=output_dir,
                prefix="bert_metrics_summary",
                save_file_type="csv",
                include_version=False,
            )

            cm_df = pd.DataFrame(
                cm,
                index=[f"Actual: {id_to_label[0]}", f"Actual: {id_to_label[1]}"],
                columns=[f"Predicted: {id_to_label[0]}", f"Predicted: {id_to_label[1]}"],
            )
            DataProcessing.save_to_file(
                cm_df,
                path=output_dir,
                prefix="bert_confusion_matrix",
                save_file_type="csv",
                include_version=False,
            )
            print(f"✓ Saved metrics and confusion matrix to: {output_dir}")

    # ---------------- Log ----------------
    log_lines = [
        "=" * 40,
        "BERT INFERENCE LOG",
        "=" * 40,
        f"Timestamp:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model dir:      {args.model_dir}",
        f"Input file:     {args.input_file}",
        f"Text column:    {args.text_column}",
        f"Label column:   {args.label_column}",
        f"Rows:           {len(df)}",
        f"Max length:     {args.max_length}",
        f"Batch size:     {args.batch_size}",
        f"Device:         {device}",
        f"Label mapping:  {id_to_label}",
        f"Output dir:     {output_dir}",
        "=" * 40,
    ]
    with open(os.path.join(output_dir, "inference_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("\n" + "=" * 40)
    print("BERT INFERENCE COMPLETE")
    print("=" * 40)
    print(f"✓ All outputs saved to: {output_dir}\n")