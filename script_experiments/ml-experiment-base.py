import os
import sys
import joblib
import warnings
warnings.filterwarnings("ignore")
import argparse
import matplotlib
matplotlib.use('Agg')  # Prevent GUI windows from opening
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional
# Get the current working directory of the script
script_dir = os.getcwd()
# Add the parent directory to the system path
sys.path.append(os.path.join(script_dir, '../'))
from metrics import EvaluationMetric
from data_processing import DataProcessing
from data_visualizing import DataVisualizing
from feature_extraction import SpacyFeatureExtraction, SentenceTransformerFeatureExtraction
from classification_models import SkLearnModelFactory

script_dir = os.path.dirname(os.path.abspath(__file__))

EMBEDDING_SIZES = {
    'spacy_small': 96,
    'spacy_medium': 300,
    'spacy_large': 300,
    'spacy_transformer': 768,
    'st_mpnet_base': 768,
    'st_distilroberta': 768,
    'st_minilm_l12': 384,
    'st_minilm_l6': 384,
}

ML_MODEL_NAMES = [
    'perceptron',
    'sgd_classifier',
    'logistic_regression',
    'ridge_classifier',
    'decision_tree_classifier',
    'random_forest_classifier',
    'gradient_boosting_classifier',
    'support_vector_machine_classifier',
    'x_gradient_boosting_classifier'
]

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

def shuffle_dataset(df, seed):
    """Shuffle dataset rows."""
    print("\n" + "="*40)
    print("SHUFFLE DATASET")
    print("="*40)
    
    shuffled_df = DataProcessing.shuffle_df(df, random_state=seed)
    print(f"Shape: {shuffled_df.shape}")
    print(f"\nPreview:\n{shuffled_df.head(7)}\n")
    
    return shuffled_df

def extract_sentence_embeddings(df, text_column='Base Sentence', embedding_model_name='spacy_large'):
    print("\n" + "="*40)
    print("EXTRACT SENTENCE EMBEDDINGS")
    print("="*40)
    print(f"Using text column: '{text_column}'")
    print(f"Using embedding model: '{embedding_model_name}'")

    if embedding_model_name.startswith('st_'):
        st_fe = SentenceTransformerFeatureExtraction(df, text_column, embedding_model_name=embedding_model_name)
        embeddings_df = st_fe.sentence_embeddings_extraction(attach_to_df=True)

    else:
        spacy_fe = SpacyFeatureExtraction(df, text_column, embedding_model_name=embedding_model_name)
        embeddings_df = spacy_fe.sentence_embeddings_extraction(attach_to_df=True)

    embeddings_col_name = f'{text_column} Embedding'

    return embeddings_df, embeddings_col_name

def split_train_test(
    df: pd.DataFrame, 
    test_size: Optional[float] = None,
    val_size: Optional[float] = None,
    seed: int = 42, 
    stratify_by: str = 'Sentence Label',
    ) -> Dict[str, Any]:
    """
    Returns:
        Dict[str, Any]: Splits dictionary as documented above.
    """
    # Normalize numeric inputs
    vs = float(val_size) if val_size else 0.0
    ts = float(test_size) if test_size else 0.0
    # Basic validations
    if ts < 0 or ts >= 1:
        raise ValueError("`test_size` must be in [0, 1), so 0 <= x < 1.")
    if vs < 0 or vs >= 1:
        raise ValueError("`val_size` must be in [0, 1), so 0 <= x < 1.")
    if (ts + vs) >= 1:
        raise ValueError("`test_size + val_size` must be < 1.")
    # Prepare labels
    if stratify_by not in df.columns:
        raise KeyError(f"`stratify_by` column '{stratify_by}' not found in DataFrame.")
    y_df = df[[stratify_by]]
    # =========================================
    # TRAIN / VAL / TEST
    # =========================================
    if ts > 0 and vs > 0:
        X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df = DataProcessing.split_data(
            features_df=df,
            labels_df=y_df,
            random_state=seed,
            val_size=vs,
            test_size=ts,
            stratify_by=stratify_by
        )
        return {
            "X_train": X_train_df, "X_val": X_val_df, "X_test": X_test_df,
            "y_train": y_train_df, "y_val": y_val_df, "y_test": y_test_df
        }
    # =========================================
    # TRAIN / TEST
    # =========================================
    X_train_df, X_test_df, y_train_df, y_test_df = DataProcessing.split_data(
        features_df=df,
        labels_df=y_df,
        random_state=seed,
        test_size=ts,
        stratify_by=stratify_by
    )
    return {
        "X_train": X_train_df, "X_test": X_test_df,
        "y_train": y_train_df, "y_test": y_test_df
    }

def save_shared_split_files(
    processed_df, args, seed_dir, script_dir
):
    """Save the seed's text/label splits, versioning them if old splits exist.

    The splitter is deterministic for a fixed seed and row order, so the embedding
    pipeline below uses the same split parameters and seed for every embedding model.
    These files intentionally contain only the original text and label columns.
    """
    split_dir = os.path.join(seed_dir, 'splits')
    os.makedirs(split_dir, exist_ok=True)
    filenames = {
        'X_train': 'x_y_train_set',
        'X_val': 'x_y_val_set',
        'X_test': 'x_y_test_set',
    }
    raw_splits = split_train_test(
        df=processed_df,
        test_size=0.2,
        val_size=args.val_size,
        seed=args.seed,
        stratify_by=args.label_column,
    )
    # If old splits exist, keep them and save this run's splits as the next version.
    # One shared number keeps train/val/test from the same run together.
    version = ''
    if any(name.startswith('x_y_') for name in os.listdir(split_dir)):
        number = max(DataProcessing.get_next_file_number(split_dir, prefix) for prefix in filenames.values())
        version = f'-v{number}'

    for split_key, prefix in filenames.items():
        X_part = raw_splits.get(split_key)
        y_key = {'X_train': 'y_train', 'X_val': 'y_val', 'X_test': 'y_test'}[split_key]
        y_part = raw_splits.get(y_key)
        if X_part is None or y_part is None:
            continue
        combined = X_part.copy()
        # Ensure exactly the text and target columns are exported, with no embeddings.
        if args.text_column not in combined.columns:
            raise KeyError(f"Text column '{args.text_column}' missing from split output.")
        combined[args.label_column] = y_part[args.label_column].to_numpy()
        combined = combined[[args.text_column, args.label_column]]
        DataProcessing.save_to_file(combined, split_dir, f'{prefix}{version}', 'csv', include_version=False)


def build_models(factory, model_names, seed, reweight_class):
    """Initialize ML models from factory."""
    models = {}
    for name in model_names:
        models[name] = factory.select_model(name, random_state=seed, class_weight=reweight_class)
    return models

def train_and_predict_models(
    ml_model_names,
    X_train_df,
    y_train_df,
    X_test_df,
    embeddings_col_name,
    label_name,
    model_checkpoint_path,
    seed,
    reweight_class,
    X_val_df=None,
    y_val_df=None,
    y_test_df=None,  # Add this
    embedding_model_name='spacy_large'
):
    """
    Train models and generate predictions.
    
    Returns
    -------
    tuple
        (predictions_dict, train_val_metrics_dict, trained_models_dict, removed_embeddings_dict)
        - predictions_dict: {model_name: predictions_array}
        - train_val_metrics_dict: {model_name: {'train_accuracy': float, 'val_accuracy': float}}
        - trained_models_dict: {model_name: model_instance}
        - removed_embeddings_dict: {'train': df, 'val': df, 'test': df}
    """
    print("\n" + "="*40)
    print(f"TRAIN & PREDICT MODELS [{embedding_model_name.upper()}]")
    print("="*40)
    print(f"Label: {label_name}")
    print(f"Models: {len(ml_model_names)}")
    trained_models_with_predictions = {}
    train_val_metrics = {}
    
    # ============================================================
    # FILTER MALFORMED EMBEDDINGS
    # ============================================================
    expected_size = EMBEDDING_SIZES.get(embedding_model_name, 300)
    print(f"Expected embedding size: {expected_size}")

    # DEBUG: Check what embeddings look like before filtering
    if len(X_train_df) > 0:
        sample_embedding = X_train_df[embeddings_col_name].iloc[0]
        sample_array = np.array(sample_embedding)
        print(f"DEBUG: Sample embedding type: {type(sample_embedding)}")
        print(f"DEBUG: Sample embedding shape: {sample_array.shape}")
        print(f"DEBUG: Sample embedding [:10]: {sample_array[:10]}")
        print(f"DEBUG: Is all zeros? {np.all(sample_array == 0)}")
    
    X_train_df = X_train_df.reset_index(drop=True)
    y_train_df = y_train_df.reset_index(drop=True)
    train_mask = X_train_df[embeddings_col_name].apply(
        lambda x: np.array(x).ndim > 0 
        and np.array(x).shape[0] == expected_size
        and not np.all(np.array(x) == 0)
    )
    removed_train = X_train_df[~train_mask]
    X_train_df = X_train_df[train_mask].reset_index(drop=True)
    y_train_df = y_train_df[train_mask].reset_index(drop=True)
    print(f"⚠️  Removed {len(removed_train)} malformed train embeddings. Remaining: {len(X_train_df)}")
    
    if X_val_df is not None and y_val_df is not None:
        X_val_df = X_val_df.reset_index(drop=True)
        y_val_df = y_val_df.reset_index(drop=True)
        val_mask = X_val_df[embeddings_col_name].apply(
            lambda x: np.array(x).ndim > 0 
            and np.array(x).shape[0] == expected_size
            and not np.all(np.array(x) == 0)
        )
        removed_val = X_val_df[~val_mask]
        X_val_df = X_val_df[val_mask].reset_index(drop=True)
        y_val_df = y_val_df[val_mask].reset_index(drop=True)
        print(f"⚠️  Removed {len(removed_val)} malformed val embeddings. Remaining: {len(X_val_df)}")
    else:
        removed_val = pd.DataFrame()
    
    if X_test_df is not None:
        X_test_df = X_test_df.reset_index(drop=True)
        if y_test_df is not None:  # Add this
            y_test_df = y_test_df.reset_index(drop=True)
        test_mask = X_test_df[embeddings_col_name].apply(
            lambda x: np.array(x).ndim > 0 
            and np.array(x).shape[0] == expected_size
            and not np.all(np.array(x) == 0)
        )
        removed_test = X_test_df[~test_mask]
        X_test_df = X_test_df[test_mask].reset_index(drop=True)
        if y_test_df is not None:  # Add this
            y_test_df = y_test_df[test_mask].reset_index(drop=True)
        print(f"⚠️  Removed {len(removed_test)} malformed test embeddings. Remaining: {len(X_test_df)}")
    else:
        removed_test = pd.DataFrame()
    
    removed_embeddings_dict = {
        'train': removed_train,
        'val': removed_val,
        'test': removed_test
    }
    
    # Check if we have any data left to train on
    if len(X_train_df) == 0:
        raise ValueError(
            f"All training embeddings were filtered out for {embedding_model_name}. "
            f"Expected size: {expected_size}. Check if embeddings are being generated correctly."
        )
    
    models = build_models(SkLearnModelFactory, ml_model_names, seed=seed, reweight_class=reweight_class)
    
    # ============================================================
    # PREPARE DATA
    # ============================================================
    # Embeddings may have inconsistent shapes — vstack normalizes them into a uniform 2D array
    X_train_list = np.vstack(X_train_df[embeddings_col_name].to_list())
    y_train_list = y_train_df.values.ravel()
    # Prepare validation data if provided
    if X_val_df is not None and y_val_df is not None:
        # Embeddings may have inconsistent shapes — vstack normalizes them into a uniform 2D array
        X_val_list = np.vstack(X_val_df[embeddings_col_name].to_list())
        y_val_list = y_val_df.values.ravel()
    else:
        X_val_list = None
        y_val_list = None
        val_acc = None
    # Prepare test data if provided
    if X_test_df is not None:
        # Embeddings may have inconsistent shapes — vstack normalizes them into a uniform 2D array
        X_test_list = np.vstack(X_test_df[embeddings_col_name].to_list())
    else:
        X_test_list = None
    print(f"\nTrain size: {len(X_train_list)}")
    print(f"Validation set: {len(X_val_list) if X_val_list is not None else 0}")
    print(f"Test size: {len(X_test_list) if X_test_list is not None else 0}\n")
    # ============================================================
    # TRAINING
    # ============================================================
    for model_name, model in models.items():
        print(f"Training {model.get_model_name()}...")
        trained_model = model.train_model(X_train_list, y_train_list)
        train_acc = trained_model.get_score(X_train_list, y_train_list)
        if X_val_list is not None:
            val_acc = trained_model.get_score(X_val_list, y_val_list)
        train_val_metrics[model_name] = {
            'train_accuracy': train_acc,
            'val_accuracy': val_acc
        }
        print(f"Accuracy: {train_val_metrics[model_name]}")
        if X_test_list is not None:
            model_predictions = trained_model.predict(X_test_list)
            trained_models_with_predictions[model_name] = (trained_model, model_predictions)
        else:
            trained_models_with_predictions[model_name] = trained_model
        checkpoint_file = f"model_checkpoint-{model_name}-{label_name}.pkl"
        checkpoint_path = os.path.join(model_checkpoint_path, checkpoint_file)
        joblib.dump(trained_model, checkpoint_path)
        print(f"  ✓ Saved checkpoint: {checkpoint_file}")
    return trained_models_with_predictions, train_val_metrics, removed_embeddings_dict, X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df

def create_results_dataframe(X_test_df, trained_models_with_predictions_dict):
    """Combine test data with model predictions."""
    print("\n" + "="*40)
    print("CREATE RESULTS DATAFRAME")
    print("="*40)
    
    results_df = X_test_df.copy()
    # Enforce Ground Truth as int
    if 'Ground Truth' in results_df.columns:
        results_df['Ground Truth'] = results_df['Ground Truth'].astype(int)
    
    for model_name, models_and_predictions in trained_models_with_predictions_dict.items():
        _, predictions = models_and_predictions
        results_df[model_name] = np.array(predictions).astype(int).tolist()
        print(f"✓ Added predictions: {model_name}")
    
    print(f"\nFinal shape: {results_df.shape}")
    print(f"\nPreview:\n{results_df.head(3)}\n")
    
    return results_df

def evaluate_models(
    trained_models_with_predictions_dict,
    X_test_df,
    y_test_df,
    embeddings_col_name,
    label_name,
    save_path,
    train_val_metrics_dict,
    seed
):
    """
    Evaluate all model predictions and save unified metrics.
    
    Parameters
    ----------
    predictions_dict : dict
        {model_name: (model, predictions_array)}
    y_test_df : pd.DataFrame
        True test labels
    label_name : str
        Name of label column
    save_path : str
        Directory path to save visualizations
    train_val_metrics_dict : dict
        {model_name: {'train_accuracy': float, 'val_accuracy': float}}
    
    Returns
    -------
    tuple
        (eval_reports_df, confusion_matrices, auc_scores)
    """
    print("\n" + "="*40)
    print("EVALUATION RESULTS")
    print("="*40)
    print(f"Label: {label_name}\n")
    
    X_test_list = X_test_df[embeddings_col_name].to_list()
    actual_labels = y_test_df.values
    actual_labels = np.array(actual_labels).astype(int)
    metrics_summary = []
    
    for model_name, model_and_predictions in trained_models_with_predictions_dict.items():
        print(f"### Model: {model_name} ###")
        
        # Get train/val metrics
        train_val_data = train_val_metrics_dict.get(model_name, {})   
        
        model, predictions = model_and_predictions
        predictions = np.array(predictions).astype(int)
        # --- GET CONTINUOUS SCORES FOR AUC MATCHING ---
        if hasattr(model.classifer, "predict_proba"):
            continuous_scores = model.classifer.predict_proba(X_test_list)[:, 1]
        elif hasattr(model.classifer, "decision_function"):
            continuous_scores = model.classifer.decision_function(X_test_list)
        else:
            continuous_scores = predictions  # Fallback just in case
        # Classification report: precision, recall, f1, test accuracy
        eval_report = EvaluationMetric.eval_classification_report(actual_labels, predictions)
        # eval_reports[f"{label_name}-{model_name}"] = eval_report
        
        # Confusion matrix
        confusion_mat, tn, fp, fn, tp = EvaluationMetric.get_confusion_matrix(actual_labels, predictions, by_category=True)
        print(f"Confusion Matrix:\n{confusion_mat}\n")
        # Save confusion matrix visualization
        save_visualizations_path = os.path.join(save_path, 'visualizations')
        DataVisualizing.confusion_matrix(
            model_name,
            confusion_mat, 
            save_visualizations_path, 
            include_version=False
        )
        print(f"✓ Saved confusion matrix: confusion_matrix_{model_name}.png\n")
        
        # ROC-AUC score
        roc_auc_score = EvaluationMetric.get_roc_auc(actual_labels, continuous_scores)
        print(f"ROC-AUC Score: {roc_auc_score:.4f}\n")
        # POC Curve
        DataVisualizing.roc_curve(
            model_name,
            model,
            X_test_list, 
            y_test_df,
            save_visualizations_path, 
            include_version=False
        )
        print(f"✓ Saved POC-CURVE: pos_curve{model_name}.png\n")
        # PR-AUC
        pr_auc_score = EvaluationMetric.get_pr_auc(actual_labels, continuous_scores)
        print(f"PR-AUC Score: {pr_auc_score:.4f}\n")
        # PR Curve
        DataVisualizing.pr_curve(
            model_name,
            model,
            X_test_list, 
            y_test_df,
            save_visualizations_path, 
            include_version=False
        )
        print(f"✓ Saved PR-CURVE: pr_curve{model_name}.png\n")
             
        # Build unified metrics row
        metrics_row = {
            'seed': seed,
            'model': model_name,
            # Get train & val metrics
            'train_accuracy': train_val_data.get('train_accuracy', None),
            'val_accuracy': train_val_data.get('val_accuracy', None),
            # Get classification report metrics
            'test_accuracy': eval_report.get('accuracy', None),
            'precision_class_0': eval_report.get('0', {}).get('precision', None),
            'precision_class_1': eval_report.get('1', {}).get('precision', None),
            'recall_class_0': eval_report.get('0', {}).get('recall', None),
            'recall_class_1': eval_report.get('1', {}).get('recall', None),
            'f1_class_0': eval_report.get('0', {}).get('f1-score', None),
            'f1_class_1': eval_report.get('1', {}).get('f1-score', None),
            'tn': tn,
            'fp': fp,
            'fn': fn,
            'tp': tp,
            # Get auc metrics
            'roc_auc': roc_auc_score,
            'pr_auc': pr_auc_score,
        }
        metrics_summary.append(metrics_row)
    
    # Save unified metrics summary
    metrics_summary_df = pd.DataFrame(metrics_summary)
    print("\n" + "="*40)
    print(f"METRICS SUMMARY WITH SEED {seed}")
    print("="*40)
    print(metrics_summary_df)
    print()
    
    return metrics_summary_df

def evaluate_and_save_results(
    trained_models_with_predictions_dict, 
    X_test_df, 
    y_test_df, 
    embeddings_col_name, 
    label_column, 
    output_dir, 
    metrics_folder_name,
    csv_prefix,
    train_val_metrics,
    seed
):
    """Run full evaluation pipeline and save results to disk."""
    print("\n" + "="*40)
    print(f"EVALUATION: {metrics_folder_name.upper()}")
    print("="*40)
    
    # Create save directory for this specific evaluation
    eval_save_path = os.path.join(output_dir, metrics_folder_name)
    os.makedirs(eval_save_path, exist_ok=True)
    
    # Save predictions dataframe
    models_predictions_df = create_results_dataframe(X_test_df, trained_models_with_predictions_dict)
    DataProcessing.save_to_file(
        models_predictions_df, 
        path=eval_save_path, 
        prefix=csv_prefix, 
        save_file_type='csv', 
        include_version=False,
        )
    print(f"✓ Saved results CSV to: {os.path.join(eval_save_path, f'{csv_prefix}.csv')}")
    
    # Generate and save metrics/visualizations
    models_metrics_df = evaluate_models(
        trained_models_with_predictions_dict, X_test_df, y_test_df, 
        embeddings_col_name, label_column, 
        eval_save_path, train_val_metrics, seed
    )
    DataProcessing.save_to_file(
        models_metrics_df, 
        path=eval_save_path, 
        prefix='metrics_summary_ml_models', 
        save_file_type='csv', 
        include_version=False,
        )
    print(f"✓ Saved metrics summary to: {os.path.join(eval_save_path, 'metrics_summary_ml_models.csv')}")

def create_experiment_log(args, experiment_name, seed_dir, ml_model_names, splits, removed_embeddings_dict, embedding_model_name):
    """Generate and save a human-readable experiment log."""
    log_lines = []
    log_lines.append("="*40)
    log_lines.append("EXPERIMENT LOG")
    log_lines.append("="*40)
    log_lines.append(f"Timestamp:         {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"Experiment:        {experiment_name}")
    log_lines.append(f"Seed:              {args.seed}")
    log_lines.append("")
    log_lines.append("--- Data ---")
    log_lines.append(f"Dataset:                     {args.dataset_path}")
    log_lines.append(f"Text Column:                 {args.text_column}")
    log_lines.append(f"Label Column:                {args.label_column}")
    log_lines.append(f"Embedding Model Name:        {embedding_model_name}")
    log_lines.append("")
    log_lines.append("--- Splits ---")
    log_lines.append(f"Val Size:          {args.val_size or 'N/A'}")
    for key in ['X_train', 'X_val', 'X_test']:
        df = splits.get(key)
        log_lines.append(f"{key} Size:       {len(df) if df is not None else 'N/A'}")
    log_lines.append("")
    log_lines.append("--- Class Weighting ---")
    log_lines.append(f"Reweight Class:    {args.reweight_class or 'N/A'}")
    log_lines.append("")
    log_lines.append("--- Models ---")
    for name in ml_model_names:
        log_lines.append(f"  - {name}")
    log_lines.append("")
    log_lines.append("="*40)
    log_lines.append("--- Malformed Embeddings Removed ---")
    if removed_embeddings_dict is not None:
        for split_name, removed_df in removed_embeddings_dict.items():
            log_lines.append(f"  {split_name}: {len(removed_df)} removed")
            if len(removed_df) > 0:
                for idx, row in removed_df.iterrows():
                    log_lines.append(f"    - Row {idx}: {str(row.get(args.text_column, 'N/A'))[:80]}")
    else:
        log_lines.append("  None")
    log_lines.append("")
    log_dir = os.path.join(seed_dir, embedding_model_name, 'experiment_log')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'experiment_log.txt')
    with open(log_path, 'w') as f:
        f.write("\n".join(log_lines))
    print(f"✓ Experiment log saved to: {log_path}")

if __name__ == "__main__":
    """
    usage: 
    python ml-experiment-base.py 
        --dataset combined.csv 
        --output_dir results 
        --val_size 0.2

    python ml-experiment-base.py \
        --dataset prediction_markets/polymarket_labeled-v1.csv \
        --text_column question \
        --label_column good_contract \
        --output_path prediction_markets/polymarket/classifier_results/

    python ml-experiment-base.py \
        --dataset prediction_markets/kalshi_labeled-v1.csv \
        --text_column question \
        --label_column good_contract \
        --output_path prediction_markets/kalshi/classifier_results/

        
    """
    print("\n" + "="*40)
    print("ML CLASSIFIER PIPELINE")
    print("="*40)
    
    # ============================================================
    # 1. CONFIGURATION
    # ============================================================
    # script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='Train ML classifiers for prediction sentence classification'
    )
    
    parser.add_argument('--dataset_path', required=True, help='Path to dataset file. Dataset to learn on.')
    parser.add_argument(
        '--output_path', required=True,
        help='Exact experiment root directory; seed/model folders are created inside it.'
    )
    parser.add_argument('--text_column', default='Base Sentence', help='Text column name')
    parser.add_argument('--label_column', default='Ground Truth', help='Label column name')
    parser.add_argument('--seed', type=int, default=7, help='Random seed')
    parser.add_argument('--val_size', type=float, default=None, help='Validation set size (0-1)')
    parser.add_argument('--reweight_class', default=None, 
                        help="Penalize model for imbalanced datasets. Use 'balanced' to apply class weights.")
    parser.add_argument('--experiment_suffix', default='', 
                    help="Optional string to append to the output folder name (e.g., '-weighted')")
    parser.add_argument('--embedding_model',
                        default='spacy_small',
                        choices=['spacy_small', 'spacy_medium', 'spacy_large', 'spacy_transformer', 
                                 'st_mpnet_base', 'st_distilroberta', 'st_minilm_l12', 'st_minilm_l6'],
                        help='SpaCy embedding model to use for sentence vectorization.'
                        )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Number of randomly sampled rows. Default: full dataset.",
    )
    parser.add_argument(
        '--ml_models',
        nargs='+',
        choices=ML_MODEL_NAMES + ['all'],
        default=[
            'perceptron',
            'logistic_regression',
            'support_vector_machine_classifier'
        ],
        help='Select one or more ML models, or use "all" to train every model.'
    )

    args = parser.parse_args()

    if 'all' in args.ml_models:
        args.ml_models = ML_MODEL_NAMES.copy()
    
    # ============================================================
    # 2. EXPERIMENT SETUP
    # ============================================================

    base_data_path = DataProcessing.load_base_data_path(script_dir)

    load_dataset_path = os.path.abspath(
        os.path.join(base_data_path, args.dataset_path)
    )

    save_dataset_path = os.path.abspath(
        os.path.join(base_data_path, args.output_path, f"seed{args.seed}")
    )

    os.makedirs(save_dataset_path, exist_ok=True)

    experiment_name = os.path.basename(
        os.path.normpath(args.output_path)
    )

    print(f"\nExperiment: {experiment_name}")
    print(f"Experiment directory: {save_dataset_path}")
    print(f"Seed: {args.seed}")
    print(f"Embedding Model: {args.embedding_model}")
    print(f"Output directory: {save_dataset_path}\n")
    
    # ============================================================
    # 3. LOAD & PREPARE DATA
    # ============================================================
    

    df = load_dataset(
        dataset_path=load_dataset_path,
        text_column=args.text_column,
        label_column=args.label_column,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    
    if args.text_column not in df.columns or args.label_column not in df.columns:
        print(f"\n❌ ERROR: Required columns not found")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)
    
    processed_df = shuffle_dataset(df, seed=args.seed)
        
    # Save the common text/label splits once per seed, outside model-specific folders.
    save_shared_split_files(processed_df, args, save_dataset_path, script_dir)

    embeddings_df, embeddings_col_name = extract_sentence_embeddings(
        processed_df, 
        text_column=args.text_column,
        embedding_model_name=args.embedding_model
    )
    # ============================================================
    # 4. SPLIT DATA
    # ============================================================
    splits = split_train_test(
        df=embeddings_df, 
        test_size=0.2,
        val_size=args.val_size,
        seed=args.seed, 
        stratify_by=args.label_column,
    )
        
    # Safely extract variables (returns None if they weren't created)
    X_train_df = splits.get('X_train')
    X_val_df = splits.get('X_val')
    X_test_df = splits.get('X_test')
    
    y_train_df = splits.get('y_train')
    y_val_df = splits.get('y_val')
    y_test_df = splits.get('y_test')

    model_checkpoint_path = os.path.join(save_dataset_path, 'model_checkpoints', args.embedding_model)
    os.makedirs(model_checkpoint_path, exist_ok=True)

    # Shared text/label split CSVs were saved to seedN/splits above.
    # Model-specific directories contain model outputs, not copies of the split data.

    # ============================================================
    # 5. TRAIN MODELS
    # ============================================================
    trained_models_with_predictions_dict, train_val_metrics, removed_embeddings_dict, X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df = train_and_predict_models(
        args.ml_models, 
        X_train_df, 
        y_train_df, 
        X_test_df,
        embeddings_col_name,
        args.label_column, 
        model_checkpoint_path,
        seed=args.seed, 
        reweight_class=args.reweight_class, 
        X_val_df=X_val_df, 
        y_val_df=y_val_df,
        y_test_df=y_test_df,
        embedding_model_name=args.embedding_model
    )

    # ============================================================
    # 6. EVALUATE ON TEST SET
    # ============================================================
    evaluate_and_save_results(
        trained_models_with_predictions_dict=trained_models_with_predictions_dict, 
        X_test_df=X_test_df, 
        y_test_df=y_test_df, 
        embeddings_col_name=embeddings_col_name, 
        label_column=args.label_column, 
        output_dir=save_dataset_path, 
        metrics_folder_name=args.embedding_model,
        csv_prefix='ml_classifiers', 
        train_val_metrics=train_val_metrics,
        seed=args.seed
    )

    create_experiment_log(args, experiment_name, save_dataset_path, args.ml_models, splits, removed_embeddings_dict, args.embedding_model)

    # ============================================================
    # 7. COMPLETE
    # ============================================================
    print("\n" + "="*40)
    print("PIPELINE COMPLETE")
    print("="*40)
    print(f"Experiment: {experiment_name}")
    print(f"Training data: {args.dataset_path}")
    print(f"Embedding model: {args.embedding_model}")
    print(f"\n✓ All outputs saved to: {save_dataset_path}\n")