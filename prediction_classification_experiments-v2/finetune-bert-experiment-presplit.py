# Fine-tune a pretrained BERT model for binary single-sentence classification.
# Differs from finetune-bert-experiment bc here we take in data splits vs original conduct the splits inside
#
# Memory/robustness additions:
#   - gradient accumulation (--gradient_accumulation_steps)
#   - periodic MPS cache clearing callback
#   - step-based eval + checkpointing (--save_steps) with automatic resume

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import torch
import random
import argparse

import numpy as np
import pandas as pd

from functools import partial
from datetime import datetime
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)


from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

if script_dir not in sys.path:
    sys.path.append(script_dir)

if project_dir not in sys.path:
    sys.path.append(project_dir)

from data_processing import DataProcessing
from metrics import EvaluationMetric


# ============================================================
# CONFIGURATION HELPERS
# ============================================================

def set_all_seeds(seed):
    """Set random seeds for reproducible splits and BERT fine-tuning."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def resolve_path(base_data_path, file_path):
    """Return absolute path, checking current directory first before base_data_path."""
    if os.path.isabs(file_path):
        return file_path

    # Check if the file exists directly in current working directory
    if os.path.exists(file_path):
        return os.path.abspath(file_path)

    return os.path.join(base_data_path, file_path)


class MPSCacheCallback(TrainerCallback):
    """Periodically release cached MPS memory to limit allocator growth."""

    def __init__(self, every_n_steps=50):
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, **kwargs):
        if (
            torch.backends.mps.is_available()
            and state.global_step % self.every_n_steps == 0
        ):
            torch.mps.empty_cache()

    def on_evaluate(self, args, state, control, **kwargs):
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


# ============================================================
# DATA: LOAD + TRANSFORM LABELS
# ============================================================

def load_dataset(
    base_data_path,
    dataset_path,
    text_column,
    label_column,
    sample_size=None,
    seed=300,
):
    """Load, validate, clean, and optionally sample a dataset."""
    print("\n" + "=" * 40)
    print("LOAD DATASET")
    print("=" * 40)

    data_path = resolve_path(base_data_path, dataset_path)
    print(f"Dataset path: {data_path}")

    df = DataProcessing.load_from_file(
        data_path,
        "csv",
        sep=",",
    )

    required_columns = [text_column, label_column]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    original_count = len(df)

    df = df.dropna(
        subset=[text_column, label_column]
    ).copy()

    df[text_column] = df[text_column].astype(str).str.strip()
    df = df[df[text_column] != ""].copy()

    # Preserve original labels as readable strings.
    df[label_column] = df[label_column].astype(str).str.strip()

    if sample_size is not None:
        if sample_size > len(df):
            raise ValueError(
                f"sample_size={sample_size} exceeds usable rows={len(df)}."
            )

        df = df.sample(
            n=sample_size,
            random_state=seed,
        ).reset_index(drop=True)

        print(f"Sample size: {sample_size}")

    print(f"Original rows: {original_count}")
    print(f"Usable rows:   {len(df)}")
    print(f"Shape:         {df.shape}")

    print("\nClass distribution:")
    print(df[label_column].value_counts())

    print(f"\nPreview:\n{df[[text_column, label_column]].head(5)}\n")

    return df.reset_index(drop=True)


def create_label_mapping(df, label_column):
    """Create BERT-compatible integer IDs for exactly two labels."""
    unique_labels = sorted(df[label_column].unique().tolist())

    if len(unique_labels) != 2:
        raise ValueError(
            "This pipeline supports binary classification only. "
            f"Found {len(unique_labels)} labels: {unique_labels}"
        )

    label_to_id = {
        label: index
        for index, label in enumerate(unique_labels)
    }

    id_to_label = {
        index: label
        for label, index in label_to_id.items()
    }

    print("\nLabel mapping:")
    for label, label_id in label_to_id.items():
        print(f"  {label_id} -> {label}")

    return label_to_id, id_to_label


# ============================================================
# NO DATA SPLITS: PASS IN THE ALREADY SPLITTED FILES
# ============================================================



# ============================================================
# HUGGING FACE DATASET PREPARATION
# ============================================================

def dataframe_to_hf_dataset(df, text_column, label_id_column):
    """Convert a pandas DataFrame to a Hugging Face Dataset."""
    hf_df = df[[text_column, label_id_column]].copy()

    hf_df = hf_df.rename(
        columns={label_id_column: "labels"}
    )

    return Dataset.from_pandas(
        hf_df,
        preserve_index=False,
    )


# ============================================================
# BERT TOKENIZATION
# ============================================================

def tokenize_batch(examples, tokenizer, text_column, max_length):
    """Tokenize a batch of sentences."""
    return tokenizer(
        examples[text_column],
        truncation=True,
        max_length=max_length,
    )


def tokenize_dataset(
    dataset,
    tokenizer,
    text_column,
    max_length,
    split_name="dataset",
    original_df=None,
    label_column=None,
    show_examples=False,
):
    """Tokenize all sentences in a Hugging Face Dataset."""
    tokenized_dataset = dataset.map(
        partial(
            tokenize_batch,
            tokenizer=tokenizer,
            text_column=text_column,
            max_length=max_length,
        ),
        batched=True,
        remove_columns=[text_column],
    )

    print(f"✓ Tokenized {split_name} sentences: {len(tokenized_dataset)}")

    if show_examples and original_df is not None and label_column is not None:
        print("\n" + "=" * 40)
        print(f"TOKENIZATION MINI EXAMPLE — 3 {split_name} samples")
        print("=" * 40)

        num_examples = min(3, len(tokenized_dataset))

        for i in range(num_examples):
            example = tokenized_dataset[i]

            original_text = original_df.iloc[i][text_column]
            label = original_df.iloc[i][label_column]

            tokens = tokenizer.convert_ids_to_tokens(
                example["input_ids"]
            )

            num_real_tokens = sum(example["attention_mask"])
            num_pad_tokens = (
                len(example["attention_mask"]) - num_real_tokens
            )

            print(f"\n--- Example {i + 1} ---")
            print(f"  Original sentence : {original_text}")
            print(f"  Label ID          : {label}")
            print(f"  Tokens            : {tokens[:num_real_tokens]}")
            print(
                f"  input_ids         : "
                f"{example['input_ids'][:num_real_tokens]}"
            )
            print(
                f"  attention_mask    : "
                f"{example['attention_mask'][:num_real_tokens]} "
                f"(+ {num_pad_tokens} zeros for padding)"
            )
            print(
                f"  Total length      : {len(example['input_ids'])} "
                f"(max_length={max_length})"
            )

    return tokenized_dataset


# ============================================================
# BERT: LOAD + CONFIGURE + FINETUNE
# ============================================================

def load_pretrained_bert_classifier(
    model_name,
    label_to_id,
    id_to_label,
):
    """Load pretrained BERT and add a binary classification head."""
    print(f"\n[1/5] Loading pretrained BERT checkpoint: {model_name}")
    print("      num_labels  : 2 (binary classification)")
    print(f"      label2id    : {label_to_id}")
    print(f"      id2label    : {id_to_label}")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        label2id=label_to_id,
        id2label=id_to_label,
    )

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"      Total parameters     : {total_params:,}")
    print(f"      Trainable parameters : {trainable_params:,}")

    return model


def configure_finetuning_arguments(
    output_dir,
    learning_rate,
    train_batch_size,
    eval_batch_size,
    epochs,
    weight_decay,
    logging_steps,
    seed,
    gradient_accumulation_steps=1,
    save_steps=200,
):
    """Configure Hugging Face TrainingArguments."""
    checkpoint_dir = os.path.join(
        output_dir,
        "training_checkpoints",
    )

    use_fp16 = torch.cuda.is_available()

    print("\n[2/5] Configuring TrainingArguments")
    print(f"      Output dir          : {checkpoint_dir}")
    print(f"      Learning rate       : {learning_rate}")
    print(f"      Train batch size    : {train_batch_size}")
    print(f"      Grad accum steps    : {gradient_accumulation_steps}")
    print(f"      Effective batch     : {train_batch_size * gradient_accumulation_steps}")
    print(f"      Eval batch size     : {eval_batch_size}")
    print(f"      Epochs              : {epochs}")
    print(f"      Weight decay        : {weight_decay}")
    print("      Eval strategy       : steps")
    print("      Save strategy       : steps")
    print(f"      Eval/Save steps     : {save_steps}")
    print(f"      Logging steps       : {logging_steps}")
    print("      Save total limit    : 2")
    print(f"      FP16                : {use_fp16}")
    print(f"      Seed                : {seed}")

    return TrainingArguments(
        output_dir=checkpoint_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        eval_strategy="steps",
        eval_steps=save_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_strategy="steps",
        logging_steps=logging_steps,
        save_total_limit=2,
        fp16=use_fp16,
        report_to=[],
        seed=seed,
    )


def bert_trainer_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    # Softmax probabilities for ROC-AUC / PR-AUC (positive class)
    if isinstance(logits, torch.Tensor):
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    else:
        # Standard numpy softmax if logits is a numpy array
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = (exp_logits / exp_logits.sum(axis=-1, keepdims=True))[:, 1]

    # Calculate per-class Precision, Recall, and F1 simultaneously
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    acc = accuracy_score(labels, preds)
    roc_auc = roc_auc_score(labels, probs)
    pr_auc = average_precision_score(labels, probs)

    return {
        "accuracy": acc,
        "precision_class_0": precision[0],
        "precision_class_1": precision[1],
        "recall_class_0": recall[0],
        "recall_class_1": recall[1],
        "f1_class_0": f1[0],
        "f1_class_1": f1[1],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def build_bert_trainer(
    model,
    training_args,
    train_dataset,
    val_dataset,
    tokenizer,
):
    """Build a Hugging Face Trainer."""
    print("\n[3/5] Building Trainer")
    print(f"      Train examples      : {len(train_dataset)}")
    print(f"      Validation examples : {len(val_dataset)}")
    print("      Data collator       : dynamic batch padding")
    print("      Compute metrics     : Accuracy, Precision, Recall, F1 Score")
    print("      Callbacks           : MPSCacheCallback (every 50 steps)")

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer
        ),
        compute_metrics=bert_trainer_metrics,
        callbacks=[MPSCacheCallback(every_n_steps=50)],
    )


def run_bert_finetuning(trainer, logging_steps):
    """Run supervised BERT fine-tuning, resuming if a checkpoint exists."""
    print("\n[4/5] Starting fine-tuning...")
    print(f"      Logging frequency   : every {logging_steps} steps")
    print("      Training logs       : loss, grad_norm, learning_rate, epoch")
    print("      Validation logs     : eval_loss, Accuracy, Precision, Recall, F1 Score")

    checkpoint_dir = trainer.args.output_dir
    last_checkpoint = None

    if os.path.isdir(checkpoint_dir):
        last_checkpoint = get_last_checkpoint(checkpoint_dir)

    if last_checkpoint is not None:
        print(f"      Resuming from       : {last_checkpoint}")
    else:
        print("      Resuming from       : (none, fresh run)")

    trainer.train(resume_from_checkpoint=last_checkpoint)

    return trainer


def save_finetuned_bert(
    finetuned_model_name,
    trainer,
    tokenizer,
    output_dir,
):
    """Save fine-tuned BERT weights, configuration, and tokenizer."""
    final_model_dir = os.path.join(
        output_dir,
        finetuned_model_name,
    )

    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    print("\n[5/5] Fine-tuning complete.")
    print(f"      ✓ Saved fine-tuned BERT model to : {final_model_dir}")
    print(f"      ✓ Saved tokenizer to             : {final_model_dir}")

    return final_model_dir


# ============================================================
# EVALUATION: HELPERS
# ============================================================

def get_finetuned_bert_predictions(trainer, tokenized_dataset):
    """Generate BERT predicted labels and probability vectors."""
    print("\n" + "=" * 40)
    print("BERT PREDICTIONS")
    print("=" * 40)

    prediction_output = trainer.predict(tokenized_dataset)

    logits = prediction_output.predictions

    shifted_logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True,
    )

    exp_logits = np.exp(shifted_logits)

    probabilities = exp_logits / np.sum(
        exp_logits,
        axis=1,
        keepdims=True,
    )

    y_pred = np.argmax(
        probabilities,
        axis=1,
    )

    print(f"Number of BERT predictions : {len(y_pred)}")
    print(f"First 5 predicted labels   : {y_pred[:5]}")
    print(f"Probability matrix shape   : {probabilities.shape}")
    print(f"First probability vector   : {probabilities[0]}")

    return y_pred, probabilities


def evaluate_bert_predictions(
    y_true,
    y_pred,
    probabilities,
    split_name,
    seed,
    model_name,
):
    """Evaluate BERT predictions using shared classification metrics."""
    print("\n" + "=" * 40)
    print(f"EVALUATE BERT: {split_name.upper()}")
    print("=" * 40)

    eval_report = EvaluationMetric.eval_classification_report(
        y_true,
        y_pred,
    )

    cm, tn, fp, fn, tp = EvaluationMetric.get_confusion_matrix(
        y_true,
        y_pred,
        by_category=True,
    )

    positive_probabilities = probabilities[:, 1]

    roc_auc_score = EvaluationMetric.get_roc_auc(
        y_true,
        positive_probabilities,
    )

    pr_auc_score = EvaluationMetric.get_pr_auc(
        y_true,
        positive_probabilities,
    )

    print(f"Confusion Matrix:\n{cm}\n")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}\n")
    print(f"ROC-AUC Score: {roc_auc_score:.4f}")
    print(f"PR-AUC Score: {pr_auc_score:.4f}\n")

    metrics_df = pd.DataFrame([{
        "seed": seed,
        "model": model_name,
        "split": split_name,
        "train_accuracy": None,
        "val_accuracy": None,
        "test_accuracy": eval_report.get("accuracy", None),
        "precision_class_0": eval_report.get("0", {}).get("precision", None),
        "precision_class_1": eval_report.get("1", {}).get("precision", None),
        "recall_class_0": eval_report.get("0", {}).get("recall", None),
        "recall_class_1": eval_report.get("1", {}).get("recall", None),
        "f1_class_0": eval_report.get("0", {}).get("f1-score", None),
        "f1_class_1": eval_report.get("1", {}).get("f1-score", None),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "roc_auc": roc_auc_score,
        "pr_auc": pr_auc_score,
    }])

    print("\n" + "=" * 40)
    print(f"METRICS SUMMARY WITH SEED {seed}")
    print("=" * 40)
    print(metrics_df)
    print()

    return metrics_df, cm, eval_report


def create_bert_results_dataframe(
    source_df,
    label_column,
    y_pred,
    probabilities,
    id_to_label,
):
    """
    Attach BERT predictions and probabilities to source data.

    The original readable label column (for example, Ground Truth)
    is retained as-is. The numeric _label_id column is used for
    BERT training and evaluation.
    """
    print("\n" + "=" * 40)
    print("CREATE BERT RESULTS DATAFRAME")
    print("=" * 40)

    if label_column not in source_df.columns:
        raise ValueError(
            f"Label column '{label_column}' is not in the results dataframe."
        )

    results_df = source_df.copy()

    # Do not convert the readable original labels to integer IDs.
    results_df["BERT Predicted Label ID"] = y_pred

    results_df["BERT Predicted Label"] = [
        id_to_label[prediction]
        for prediction in y_pred
    ]

    results_df["BERT Probability Class 0"] = probabilities[:, 0]
    results_df["BERT Probability Class 1"] = probabilities[:, 1]

    print("✓ Added BERT predicted labels and probabilities")
    print(f"\nFinal shape: {results_df.shape}")
    print(f"\nPreview:\n{results_df.head(3)}\n")

    return results_df


def create_confusion_matrix_dataframe(cm, id_to_label):
    """Add readable actual and predicted labels to a confusion matrix."""
    return pd.DataFrame(
        cm,
        index=[
            f"Actual: {id_to_label[0]}",
            f"Actual: {id_to_label[1]}",
        ],
        columns=[
            f"Predicted: {id_to_label[0]}",
            f"Predicted: {id_to_label[1]}",
        ],
    )


# ============================================================
# EVALUATION: SAVE RESULTS
# ============================================================

def evaluate_and_save_bert_results(
    trainer,
    tokenized_dataset,
    original_df,
    label_id_column,
    label_column,
    id_to_label,
    split_name,
    seed,
    output_dir,
    model_name,
    csv_prefix="finetuned_bert_predictions",
):
    """Run BERT prediction, evaluation, and output saving for one split."""
    print("\n" + "=" * 40)
    print(f"BERT EVALUATE AND SAVE: {split_name.upper()}")
    print("=" * 40)

    split_dir = os.path.join(
        output_dir,
        split_name,
    )

    os.makedirs(split_dir, exist_ok=True)
    print(f"✓ Output directory: {split_dir}")

    y_pred, probabilities = get_finetuned_bert_predictions(
        trainer=trainer,
        tokenized_dataset=tokenized_dataset,
    )

    y_true = original_df[label_id_column].to_numpy()

    print(f"\nNumber of ground-truth labels : {len(y_true)}")
    print(f"First 5 ground-truth labels   : {y_true[:5]}")

    predictions_df = create_bert_results_dataframe(
        source_df=original_df,
        label_column=label_column,
        y_pred=y_pred,
        probabilities=probabilities,
        id_to_label=id_to_label,
    )

    DataProcessing.save_to_file(
        predictions_df,
        path=split_dir,
        prefix=csv_prefix,
        save_file_type="csv",
        include_version=False,
    )

    metrics_df, cm, eval_report = evaluate_bert_predictions(
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probabilities,
        split_name=split_name,
        seed=seed,
        model_name=model_name,
    )

    DataProcessing.save_to_file(
        metrics_df,
        path=split_dir,
        prefix="bert_metrics_summary",
        save_file_type="csv",
        include_version=False,
    )

    confusion_matrix_df = create_confusion_matrix_dataframe(
        cm=cm,
        id_to_label=id_to_label,
    )

    DataProcessing.save_to_file(
        confusion_matrix_df,
        path=split_dir,
        prefix="bert_confusion_matrix",
        save_file_type="csv",
        include_version=False,
    )

    print(
        f"✓ Saved predictions: "
        f"{os.path.join(split_dir, f'{csv_prefix}.csv')}"
    )

    print(
        f"✓ Saved metrics: "
        f"{os.path.join(split_dir, 'bert_metrics_summary.csv')}"
    )

    print(
        f"✓ Saved confusion matrix: "
        f"{os.path.join(split_dir, 'bert_confusion_matrix.csv')}"
    )

    return metrics_df, cm, eval_report


def evaluate_external_datasets(
    external_dataset_paths,
    base_data_path,
    trainer,
    tokenizer,
    text_column,
    label_column,
    label_to_id,
    id_to_label,
    output_dir,
    max_length,
    seed,
    model_name,
    sample_size=None,
):
    """Evaluate a fine-tuned BERT classifier on external labeled datasets."""
    if not external_dataset_paths:
        print("\nNo external datasets provided.")
        return

    print("\n" + "=" * 40)
    print("CROSS-DOMAIN EVALUATION")
    print("=" * 40)

    label_id_column = "_label_id"

    for dataset_path in external_dataset_paths:
        dataset_name = os.path.splitext(
            os.path.basename(dataset_path)
        )[0]

        print("\n" + "=" * 40)
        print(f"EXTERNAL DATASET: {dataset_name}")
        print("=" * 40)

        external_df = load_dataset(
            base_data_path=base_data_path,
            dataset_path=dataset_path,
            text_column=text_column,
            label_column=label_column,
            sample_size=sample_size,
            seed=seed,
        )

        external_df[label_id_column] = external_df[
            label_column
        ].map(label_to_id)

        unknown_labels = external_df[
            external_df[label_id_column].isna()
        ][label_column].unique()

        if len(unknown_labels) > 0:
            print(
                f"⚠️ Skipping {dataset_name}. "
                f"Unknown labels: {unknown_labels.tolist()}"
            )
            continue

        external_df[label_id_column] = external_df[
            label_id_column
        ].astype(int)

        external_dataset = dataframe_to_hf_dataset(
            external_df,
            text_column=text_column,
            label_id_column=label_id_column,
        )

        tokenized_external_dataset = tokenize_dataset(
            dataset=external_dataset,
            tokenizer=tokenizer,
            text_column=text_column,
            max_length=max_length,
            split_name=f"external_{dataset_name}",
        )

        evaluate_and_save_bert_results(
            trainer=trainer,
            tokenized_dataset=tokenized_external_dataset,
            original_df=external_df,
            label_id_column=label_id_column,
            label_column=label_column,
            id_to_label=id_to_label,
            split_name=f"external_{dataset_name}",
            seed=seed,
            output_dir=output_dir,
            model_name=model_name,
            csv_prefix=f"bert_predictions_{dataset_name}",
        )


# ============================================================
# EXPERIMENT SUMMARY + LOG
# ============================================================

def get_split_metric(metrics_df, metric_name):
    """Extract one metric from a one-row split metrics DataFrame."""
    if metrics_df is None or metrics_df.empty:
        return None

    return metrics_df.iloc[0].get(metric_name, None)


def create_experiment_summary(
    train_metrics_df,
    val_metrics_df,
    test_metrics_df,
    output_dir,
    seed,
):
    """Combine train, validation, and test metrics into one seed-level row."""
    reference_metrics_df = (
        test_metrics_df
        if test_metrics_df is not None
        else val_metrics_df
    )

    metrics_summary_bert_df = pd.DataFrame([{
        "seed": get_split_metric(reference_metrics_df, "seed"),
        "model": get_split_metric(reference_metrics_df, "model"),

        # Accuracy
        "train_accuracy": get_split_metric(train_metrics_df, "test_accuracy"),
        "val_accuracy": get_split_metric(val_metrics_df, "test_accuracy"),
        "test_accuracy": get_split_metric(test_metrics_df, "test_accuracy"),

        # Precision Class 0 & 1
        "train_precision_class_0": get_split_metric(train_metrics_df, "precision_class_0"),
        "train_precision_class_1": get_split_metric(train_metrics_df, "precision_class_1"),
        "val_precision_class_0": get_split_metric(val_metrics_df, "precision_class_0"),
        "val_precision_class_1": get_split_metric(val_metrics_df, "precision_class_1"),
        "test_precision_class_0": get_split_metric(test_metrics_df, "precision_class_0"),
        "test_precision_class_1": get_split_metric(test_metrics_df, "precision_class_1"),

        # Recall Class 0 & 1
        "train_recall_class_0": get_split_metric(train_metrics_df, "recall_class_0"),
        "train_recall_class_1": get_split_metric(train_metrics_df, "recall_class_1"),
        "val_recall_class_0": get_split_metric(val_metrics_df, "recall_class_0"),
        "val_recall_class_1": get_split_metric(val_metrics_df, "recall_class_1"),
        "test_recall_class_0": get_split_metric(test_metrics_df, "recall_class_0"),
        "test_recall_class_1": get_split_metric(test_metrics_df, "recall_class_1"),

        # F1 Class 0 & 1
        "train_f1_class_0": get_split_metric(train_metrics_df, "f1_class_0"),
        "train_f1_class_1": get_split_metric(train_metrics_df, "f1_class_1"),
        "val_f1_class_0": get_split_metric(val_metrics_df, "f1_class_0"),
        "val_f1_class_1": get_split_metric(val_metrics_df, "f1_class_1"),
        "test_f1_class_0": get_split_metric(test_metrics_df, "f1_class_0"),
        "test_f1_class_1": get_split_metric(test_metrics_df, "f1_class_1"),

        # AUC
        "train_roc_auc": get_split_metric(train_metrics_df, "roc_auc"),
        "val_roc_auc": get_split_metric(val_metrics_df, "roc_auc"),
        "test_roc_auc": get_split_metric(test_metrics_df, "roc_auc"),

        "train_pr_auc": get_split_metric(train_metrics_df, "pr_auc"),
        "val_pr_auc": get_split_metric(val_metrics_df, "pr_auc"),
        "test_pr_auc": get_split_metric(test_metrics_df, "pr_auc"),
    }])

    DataProcessing.save_to_file(
        metrics_summary_bert_df,
        path=output_dir,
        prefix=f"metrics_summary_bert{seed}",
        save_file_type="csv",
        include_version=False,
    )

    print("\n" + "=" * 40)
    print("BERT EXPERIMENT SUMMARY")
    print("=" * 40)
    print(metrics_summary_bert_df)

    print(
        f"\n✓ Saved BERT summary to: "
        f"{os.path.join(output_dir, f'metrics_summary_bert{seed}.csv')}"
    )

    return metrics_summary_bert_df



def create_bert_experiment_log(
    args,
    experiment_name,
    output_dir,
    train_df,
    val_df,
    test_df,
    label_to_id,
    final_model_dir,
):
    """Save a readable record of the BERT experiment configuration."""
    log_lines = [
        "=" * 40,
        "BERT SENTENCE CLASSIFICATION EXPERIMENT LOG",
        "=" * 40,
        f"Timestamp:              {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Experiment:             {experiment_name}",
        f"Seed:                   {args.seed}",
        "",
        "--- Data ---",
        f"Dataset:                {args.train_file}",
        f"Text Column:            {args.text_column}",
        f"Label Column:           {args.label_column}",
        f"Sample Size:            {args.sample_size}",
        "",
        "--- Splits ---",
        f"Validation File:        {args.val_file}",
        f"Test File:              {args.test_file}",
        f"Train Rows:             {len(train_df)}",
        f"Validation Rows:        {len(val_df)}",
        f"Test Rows:              {len(test_df) if test_df is not None else 'N/A'}",
        "",
        "--- BERT Model ---",
        f"Pretrained Checkpoint:  {args.model_name}",
        f"Finetuned Model Name:   {args.finetuned_model_name}",
        f"Finetuned Model Path:   {final_model_dir}",
        f"Number of Labels:       {len(label_to_id)}",
        "",
        "--- Training Arguments ---",
        f"Epochs:                 {args.epochs}",
        f"Learning Rate:          {args.learning_rate}",
        f"Weight Decay:           {args.weight_decay}",
        f"Train Batch Size:       {args.train_batch_size}",
        f"Grad Accumulation:      {args.gradient_accumulation_steps}",
        f"Effective Batch Size:   {args.train_batch_size * args.gradient_accumulation_steps}",
        f"Evaluation Batch Size:  {args.eval_batch_size}",
        f"Maximum Token Length:   {args.max_length}",
        f"Logging Steps:          {args.logging_steps}",
        f"Eval/Save Steps:        {args.save_steps}",
        f"FP16:                   {torch.cuda.is_available()}",
        "",
        "--- Label Mapping ---",
    ]

    for label, label_id in label_to_id.items():
        log_lines.append(f"  {label_id} -> {label}")

    log_lines.append("")
    log_lines.append("--- External Test Datasets ---")

    if args.test_datasets:
        for dataset_path in args.test_datasets:
            log_lines.append(f"  - {dataset_path}")
    else:
        log_lines.append("  None")

    log_lines.extend([
        "",
        "--- Output ---",
        f"Output Directory:       {output_dir}",
        "=" * 40,
    ])

    log_dir = os.path.join(
        output_dir,
        "experiment_log",
    )

    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(
        log_dir,
        "experiment_log.txt",
    )

    with open(log_path, "w", encoding="utf-8") as file:
        file.write("\n".join(log_lines))

    print(f"✓ Experiment log saved to: {log_path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    """
    Example:

    python finetune-bert-experiment-presplit.py \
        --train_file ../data/classification_results/naacl_2026_submission-testing/tolsa_naacl_2026_2027_main_columns_v1_2026-12-09/seed3/in_domain/bert-large-cased/data_splits/x_y_train_set.csv \
        --val_file ../data/classification_results/naacl_2026_submission-testing/tolsa_naacl_2026_2027_main_columns_v1_2026-12-09/seed3/in_domain/bert-large-cased/data_splits/x_y_val_set.csv \
        --test_file ../data/classification_results/naacl_2026_submission-testing/tolsa_naacl_2026_2027_main_columns_v1_2026-12-09/seed3/in_domain/bert-large-cased/data_splits/x_y_test_set.csv \
        --save_path ../data/classification_results/naacl_2026_submission-testing \
        --text_column "Base Sentence" \
        --label_column "Ground Truth" \
        --model_name bert-base-cased \
        --seed 3 \
        --max_length 128 \
        --epochs 3 \
        --learning_rate 2e-5 \
        --weight_decay 0.01 \
        --train_batch_size 8 \
        --gradient_accumulation_steps 2 \
        --eval_batch_size 16 \
        --logging_steps 10 \
        --save_steps 200 \
        --finetuned_model_name tolsa-bert
    """

    print("\n" + "=" * 40)
    print("BERT SENTENCE CLASSIFICATION PIPELINE")
    print("=" * 40)

    # ============================================================
    # CONFIGURATION
    # ============================================================

    base_data_path = DataProcessing.load_base_data_path(
        script_dir
    )

    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a pretrained BERT model for "
            "binary single-sentence classification."
        )
    )

    parser.add_argument(
        "--train_file",
        required=True,
        help="Path to the training split CSV file.",
    )
    parser.add_argument(
        "--val_file",
        required=True,
        help="Path to the validation split CSV file.",
    )
    parser.add_argument(
        "--test_file",
        default=None,
        help="Optional path to the testing split CSV file.",
    )


    parser.add_argument(
        "--save_path",
        required=True,
        help="Directory in which experiment outputs are saved.",
    )

    parser.add_argument(
        "--text_column",
        default="Base Sentence",
        help="Name of the sentence-text column.",
    )

    parser.add_argument(
        "--label_column",
        default="Ground Truth",
        help="Name of the readable classification-label column.",
    )

    parser.add_argument(
        "--model_name",
        default="bert-base-cased",
        help="Hugging Face pretrained BERT checkpoint.",
    )

    parser.add_argument(
        "--seed", # 3, 7, 33
        type=int,
        default=300,
        help="Random seed for reproducibility.",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum BERT tokenizer output length.",
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=3, # used to be 1, update to 3
        help="Number of fine-tuning epochs.",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="AdamW learning rate for fine-tuning.",
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight-decay regularization.",
    )

    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Training batch size per device.",
    )

    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="Validation and test batch size per device.",
    )

    parser.add_argument(
        "--logging_steps",
        type=int,
        default=25,
        help="Number of optimizer steps between Trainer progress logs.",
    )

    parser.add_argument(
        "--save_steps",
        type=int,
        default=200,
        help="Evaluate and save a checkpoint every N optimizer steps.",
    )

    parser.add_argument(
        "--finetuned_model_name",
        default="tolsa-bert",
        help="Directory name for the saved fine-tuned model.",
    )

    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Optional random debug sample size. Default: all usable rows.",
    )

    parser.add_argument(
        "--test_datasets",
        nargs="*",
        default=None,
        help="Optional labeled external datasets for evaluation.",
    )

    args = parser.parse_args()

    set_all_seeds(args.seed)

    # ============================================================
    # EXPERIMENT SETUP
    # ============================================================

    current_date = datetime.now().strftime("%Y-%m-%d")

    dataset_filename = os.path.basename(args.train_file)
    dataset_base = os.path.splitext(dataset_filename)[0]

    # NOTE: the date is part of the output path. To resume a crashed run
    # on a different day, temporarily hard-code current_date to the
    # original run's date so the checkpoint folder is found.
    experiment_name = f"{dataset_base}_{current_date}"

    # In main:
    train_df = load_dataset(
        base_data_path=base_data_path,
        dataset_path=args.train_file,
        text_column=args.text_column,
        label_column=args.label_column,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    val_df = load_dataset(
        base_data_path=base_data_path,
        dataset_path=args.val_file,
        text_column=args.text_column,
        label_column=args.label_column,
        seed=args.seed,
    )

    test_df = None
    if args.test_file:
        test_df = load_dataset(
            base_data_path=base_data_path,
            dataset_path=args.test_file,
            text_column=args.text_column,
            label_column=args.label_column,
            seed=args.seed,
        )

    # Fit mapping on train labels
    label_to_id, id_to_label = create_label_mapping(train_df, args.label_column)
    label_id_column = "_label_id"

    train_df[label_id_column] = train_df[args.label_column].map(label_to_id).astype(int)
    val_df[label_id_column] = val_df[args.label_column].map(label_to_id).astype(int)
    if test_df is not None:
        test_df[label_id_column] = test_df[args.label_column].map(label_to_id).astype(int)


    output_dir = os.path.join(
        args.save_path,
        experiment_name,
        f"seed{args.seed}",
        "in_domain",
        args.model_name,
    )

    os.makedirs(output_dir, exist_ok=True)

    print(f"Dataset base: {dataset_base}")
    print(f"Experiment name: {experiment_name}")
    print(f"Output directory: {output_dir}")





    # ============================================================
    # HUGGING FACE DATASET PREPARATION
    # ============================================================

    train_dataset = dataframe_to_hf_dataset(
        train_df,
        text_column=args.text_column,
        label_id_column=label_id_column,
    )

    val_dataset = dataframe_to_hf_dataset(
        val_df,
        text_column=args.text_column,
        label_id_column=label_id_column,
    )

    if test_df is not None:
        test_dataset = dataframe_to_hf_dataset(
            test_df,
            text_column=args.text_column,
            label_id_column=label_id_column,
        )
    else:
        test_dataset = None

    # ============================================================
    # BERT TOKENIZE
    # ============================================================

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name
    )

    tokenized_train_dataset = tokenize_dataset(
        dataset=train_dataset,
        tokenizer=tokenizer,
        text_column=args.text_column,
        max_length=args.max_length,
        split_name="training",
        original_df=train_df,
        label_column=label_id_column,
        show_examples=True,
    )

    tokenized_val_dataset = tokenize_dataset(
        dataset=val_dataset,
        tokenizer=tokenizer,
        text_column=args.text_column,
        max_length=args.max_length,
        split_name="validation",
    )

    if test_dataset is not None:
        tokenized_test_dataset = tokenize_dataset(
            dataset=test_dataset,
            tokenizer=tokenizer,
            text_column=args.text_column,
            max_length=args.max_length,
            split_name="in_domain_test",
        )
    else:
        tokenized_test_dataset = None
        print("✓ Tokenized in-domain test sentences: 0")

    # ============================================================
    # BERT FINETUNE: LOAD + CONFIGURE + TRAIN + SAVE
    # ============================================================

    model = load_pretrained_bert_classifier(
        model_name=args.model_name,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
    )

    training_args = configure_finetuning_arguments(
        output_dir=output_dir,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        seed=args.seed,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
    )

    trainer = build_bert_trainer(
        model=model,
        training_args=training_args,
        train_dataset=tokenized_train_dataset,
        val_dataset=tokenized_val_dataset,
        tokenizer=tokenizer,
    )

    trainer = run_bert_finetuning(
        trainer=trainer,
        logging_steps=args.logging_steps,
    )

    final_model_dir = save_finetuned_bert(
        finetuned_model_name=args.finetuned_model_name,
        trainer=trainer,
        tokenizer=tokenizer,
        output_dir=output_dir,
    )

    # ============================================================
    # EVALUATION: TRAINING
    # ============================================================

    train_metrics_df, train_cm, train_report = (
        evaluate_and_save_bert_results(
            trainer=trainer,
            tokenized_dataset=tokenized_train_dataset,
            original_df=train_df,
            label_id_column=label_id_column,
            label_column=args.label_column,
            id_to_label=id_to_label,
            split_name="training",
            seed=args.seed,
            output_dir=output_dir,
            model_name=args.finetuned_model_name,
            csv_prefix="bert_predictions_train",
        )
    )

    # ============================================================
    # EVALUATION: VALIDATION
    # ============================================================

    val_metrics_df, val_cm, val_report = (
        evaluate_and_save_bert_results(
            trainer=trainer,
            tokenized_dataset=tokenized_val_dataset,
            original_df=val_df,
            label_id_column=label_id_column,
            label_column=args.label_column,
            id_to_label=id_to_label,
            split_name="validation",
            seed=args.seed,
            output_dir=output_dir,
            model_name=args.finetuned_model_name,
            csv_prefix="bert_predictions_val",
        )
    )

    # ============================================================
    # EVALUATION: IN-DOMAIN TEST
    # ============================================================

    test_metrics_df = None

    if test_df is not None and tokenized_test_dataset is not None:
        test_metrics_df, test_cm, test_report = (
            evaluate_and_save_bert_results(
                trainer=trainer,
                tokenized_dataset=tokenized_test_dataset,
                original_df=test_df,
                label_id_column=label_id_column,
                label_column=args.label_column,
                id_to_label=id_to_label,
                split_name="in_domain_test",
                seed=args.seed,
                output_dir=output_dir,
                model_name=args.finetuned_model_name,
                csv_prefix="bert_predictions_test",
            )
        )

    # ============================================================
    # EVALUATION: EXTERNAL DATASETS
    # ============================================================

    evaluate_external_datasets(
        external_dataset_paths=args.test_datasets,
        base_data_path=base_data_path,
        trainer=trainer,
        tokenizer=tokenizer,
        text_column=args.text_column,
        label_column=args.label_column,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
        output_dir=output_dir,
        max_length=args.max_length,
        seed=args.seed,
        model_name=args.finetuned_model_name,
        sample_size=args.sample_size,
    )

    # ============================================================
    # EXPERIMENT SUMMARY + LOG
    # ============================================================

    metrics_summary_bert_df = create_experiment_summary(
        train_metrics_df=train_metrics_df,
        val_metrics_df=val_metrics_df,
        test_metrics_df=test_metrics_df,
        output_dir=output_dir,
        seed = args.seed,
    )

    create_bert_experiment_log(
        args=args,
        experiment_name=experiment_name,
        output_dir=output_dir,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        label_to_id=label_to_id,
        final_model_dir=final_model_dir,
    )

    # ============================================================
    # COMPLETE
    # ============================================================

    print("\n" + "=" * 40)
    print("BERT PIPELINE COMPLETE")
    print("=" * 40)
    print(f"Experiment:          {experiment_name}")
    print(f"Pretrained model:    {args.model_name}")
    print(f"Fine-tuned model:    {args.finetuned_model_name}")
    print(f"Number of labels:    {len(label_to_id)}")
    print(f"\n✓ All outputs saved to: {output_dir}\n")