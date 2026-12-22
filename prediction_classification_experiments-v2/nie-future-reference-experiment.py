# =============================================================================
# Nie et al. (2016)
# Future-Oriented Expression Detection

# Nie, A., Shepard, J., Choi, J., Copley, B., & Wolff, P. (2015, June). Computational Exploration of the Linguistic Structures of Future-Oriented Expression: Classification and Categorization. In NAACL-HLT 2015 Student Research Workshop (SRW) (Vol. 867, No. 164,772, p. 168).

# https://aclanthology.org/N15-2023.pdf

#
# Reproduces:
#   Rule-Based Future Reference Detection
#
# Based on:
# "Computational Exploration of the Linguistic Structures
# of Future-Oriented Expression:
# Classification and Categorization"
#
# DOES:
#   - Future-oriented sentence detection
#   - Future lexical cues
#   - Future modal cues
#   - Future noun cues
#   - Future adjective cues
#   - Future adverb cues
#   - Future temporal cues
#
# DOES NOT:
#   - Stanford Parser
#   - Tregex
#   - ADAGRAD
#   - LDA
#   - Topic Discovery
#
# PURPOSE:
# Evaluate whether Future Reference Detection aligns
# with TOLSA-M predictive statement identification.
# =============================================================================

import os
import re
import sys
import argparse
import pandas as pd

from datetime import datetime

# =============================================================================
# PROJECT IMPORTS
# =============================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

if script_dir not in sys.path:
    sys.path.append(script_dir)

if project_dir not in sys.path:
    sys.path.append(project_dir)

from metrics import EvaluationMetric
from data_processing import DataProcessing

# =============================================================================
# FUTURE RULE CATEGORIES
# Derived from released Nie et al. rule inventory
# =============================================================================

# -------------------------------------------------------------------------
# Modal Verbs
# -------------------------------------------------------------------------

FUTURE_MODALS = [

    "will",
    "shall",
    "would",

    "may",
    "might",

    "can",
    "could",

    "should",
    "must",

    "going to"
]

# -------------------------------------------------------------------------
# Verbs
# -------------------------------------------------------------------------

FUTURE_VERBS = [

    "want",
    "hope",
    "hoping",

    "plan",
    "plans",
    "planned",
    "planning",

    "choose",
    "chooses",
    "choosing",
    "chosen",

    "schedule",
    "scheduled",
    "scheduling",

    "consider",
    "considers",
    "considered",

    "need",
    "needs",
    "needed",

    "look forward",

    "figure out",

    "supposed"
]

# -------------------------------------------------------------------------
# Future Nouns
# -------------------------------------------------------------------------

FUTURE_NOUNS = [

    "need",
    "hope",
    "goal",
    "goals",

    "choice",
    "choices",

    "consequence",
    "consequences",

    "plan",
    "plans",

    "schedule",
    "schedules",

    "future"
]

# -------------------------------------------------------------------------
# Future Adjectives
# -------------------------------------------------------------------------

FUTURE_ADJECTIVES = [

    "future",
    "upcoming",
    "imminent",
    "impending",
    "ready",

    "potential",

    "able",
    "enough",
    "willing",

    "likely",
    "excited"
]

# -------------------------------------------------------------------------
# Future Adverbs
# -------------------------------------------------------------------------

FUTURE_ADVERBS = [

    "soon",
    "ahead",

    "sometime",

    "potentially",

    "tonight",
    "tomorrow",

    "later"
]

# -------------------------------------------------------------------------
# Future Time Expressions
# -------------------------------------------------------------------------

FUTURE_TIME = [

    "next year",
    "next month",
    "next week",
    "next quarter",

    "coming year",
    "coming month",
    "coming week",

    "this weekend",

    "later today",

    "by next",
    "by tomorrow"
]

# =============================================================================
# MATCH FUNCTIONS
# =============================================================================

def find_matches(text, terms):

    text = text.lower()

    matches = []

    for term in terms:

        pattern = rf"\b{re.escape(term)}\b"

        if re.search(pattern, text):

            matches.append(term)

    return matches


# =============================================================================
# FUTURE DETECTION
# =============================================================================

def identify_future_reference(sentence):

    modal_matches = find_matches(
        sentence,
        FUTURE_MODALS
    )

    verb_matches = find_matches(
        sentence,
        FUTURE_VERBS
    )

    noun_matches = find_matches(
        sentence,
        FUTURE_NOUNS
    )

    adjective_matches = find_matches(
        sentence,
        FUTURE_ADJECTIVES
    )

    adverb_matches = find_matches(
        sentence,
        FUTURE_ADVERBS
    )

    temporal_matches = find_matches(
        sentence,
        FUTURE_TIME
    )

    future_prediction = int(

        any([
            modal_matches,
            verb_matches,
            noun_matches,
            adjective_matches,
            adverb_matches,
            temporal_matches
        ])
    )

    return pd.Series({

        "Rule_Modals":
            int(len(modal_matches) > 0),

        "Rule_Verbs":
            int(len(verb_matches) > 0),

        "Rule_Nouns":
            int(len(noun_matches) > 0),

        "Rule_Adjectives":
            int(len(adjective_matches) > 0),

        "Rule_Adverbs":
            int(len(adverb_matches) > 0),

        "Rule_Time":
            int(len(temporal_matches) > 0),

        "Matched_Modals":
            "; ".join(modal_matches),

        "Matched_Verbs":
            "; ".join(verb_matches),

        "Matched_Nouns":
            "; ".join(noun_matches),

        "Matched_Adjectives":
            "; ".join(adjective_matches),

        "Matched_Adverbs":
            "; ".join(adverb_matches),

        "Matched_Time":
            "; ".join(temporal_matches),

        "Nie2016_Future":
            future_prediction
    })


# =============================================================================
# OUTPUT DIRECTORY
# =============================================================================

def create_output_directory(args):

    current_date = datetime.now().strftime(
        "%Y-%m-%d"
    )

    dataset_filename = os.path.basename(
        args.dataset
    )

    dataset_base = os.path.splitext(
        dataset_filename
    )[0]

    experiment_name = (
        f"{dataset_base}_{current_date}"
    )

    output_dir = os.path.join(

        args.save_path,

        experiment_name,

        f"seed{args.seed}",

        "in_domain",

        "nie2016_future_reference"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    print(
        f"\n✓ Output Directory:\n{output_dir}"
    )

    return output_dir


# =============================================================================
# LOAD DATASET
# =============================================================================

def load_dataset(
    base_data_path,
    dataset_path
):

    print("\n" + "=" * 40)
    print("LOAD DATASET")
    print("=" * 40)

    if os.path.isabs(dataset_path):

        data_path = dataset_path

    else:

        data_path = os.path.join(
            base_data_path,
            dataset_path
        )

    print(
        f"Dataset: {data_path}"
    )

    df = DataProcessing.load_from_file(

        data_path,
        "csv",
        sep=","
    )

    print(
        f"Shape: {df.shape}"
    )

    return df


# =============================================================================
# DISTRIBUTIONS
# =============================================================================

def create_distribution(df):

    return pd.DataFrame({

        "Category": [

            "Modal",
            "Verb",
            "Noun",
            "Adjective",
            "Adverb",
            "Temporal"
        ],

        "Count": [

            df["Rule_Modals"].sum(),
            df["Rule_Verbs"].sum(),
            df["Rule_Nouns"].sum(),
            df["Rule_Adjectives"].sum(),
            df["Rule_Adverbs"].sum(),
            df["Rule_Time"].sum()
        ]
    })


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_model(
    df,
    label_name,
    seed
):

    y_true = (
        df[label_name]
        .astype(int)
        .values
    )

    y_pred = (
        df["Nie2016_Future"]
        .astype(int)
        .values
    )

    report = (
        EvaluationMetric
        .eval_classification_report(
            y_true,
            y_pred
        )
    )

    confusion_mat, tn, fp, fn, tp = (

        EvaluationMetric
        .get_confusion_matrix(

            y_true,
            y_pred,

            by_category=True
        )
    )

    roc_auc_score = (
        EvaluationMetric
        .get_roc_auc(
            y_true,
            y_pred
        )
    )

    pr_auc_score = (
        EvaluationMetric
        .get_pr_auc(
            y_true,
            y_pred
        )
    )

    metrics_summary_df = pd.DataFrame([{

        "seed":
            seed,

        "model":
            "nie2016_future_reference",

        "train_accuracy":
            None,

        "val_accuracy":
            None,

        "test_accuracy":
            report.get(
                "accuracy",
                None
            ),

        "precision_class_0":
            report.get(
                "0",
                {}
            ).get(
                "precision",
                None
            ),

        "precision_class_1":
            report.get(
                "1",
                {}
            ).get(
                "precision",
                None
            ),

        "recall_class_0":
            report.get(
                "0",
                {}
            ).get(
                "recall",
                None
            ),

        "recall_class_1":
            report.get(
                "1",
                {}
            ).get(
                "recall",
                None
            ),

        "f1_class_0":
            report.get(
                "0",
                {}
            ).get(
                "f1-score",
                None
            ),

        "f1_class_1":
            report.get(
                "1",
                {}
            ).get(
                "f1-score",
                None
            ),

        "tn":
            tn,

        "fp":
            fp,

        "fn":
            fn,

        "tp":
            tp,

        "roc_auc":
            roc_auc_score,

        "pr_auc":
            pr_auc_score
    }])

    return metrics_summary_df, confusion_mat


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    """
    python nie-future-reference-experiment.py \
        --dataset ../data/combined_datasets/naacl_2026_submission/naacl_2026_submission.csv \
        --text_column "Base Sentence" \
        --label_column "Ground Truth" \
        --seed 300
    """

    parser = argparse.ArgumentParser(
        description=
        "Nie et al. (2016) Future Reference Baseline"
    )

    base_data_path = (
        DataProcessing
        .load_base_data_path(
            script_dir
        )
    )

    parser.add_argument(
        "--dataset",
        default=os.path.join(
            base_data_path,
            "combined_datasets/naacl_2026_submission/naacl_2026_submission.csv"
        )
    )

    parser.add_argument(
        "--text_column",
        default="Base Sentence"
    )

    parser.add_argument(
        "--label_column",
        default="Ground Truth"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=300
    )

    parser.add_argument(
        "--save_path",
        default=os.path.join(
            base_data_path,
            "classification_results"
        )
    )

    args = parser.parse_args()

    output_dir = create_output_directory(
        args
    )

    df = load_dataset(
        base_data_path,
        args.dataset
    )

    print(
        "\nApplying Future Reference Rules..."
    )

    rule_results = (
        df[
            args.text_column
        ]
        .astype(str)
        .apply(
            identify_future_reference
        )
    )

    df = pd.concat(
        [df, rule_results],
        axis=1
    )

    metrics_summary_df, confusion_mat = (
        evaluate_model(
            df=df,
            label_name=args.label_column,
            seed=args.seed
        )
    )

    summary_df = pd.DataFrame({

        "Metric": [

            "Future Reference",
            "Not Future Reference",

            "Modal Rules",
            "Verb Rules",
            "Noun Rules",
            "Adjective Rules",
            "Adverb Rules",
            "Temporal Rules"
        ],

        "Count": [

            df["Nie2016_Future"].sum(),

            len(df) -
            df["Nie2016_Future"].sum(),

            df["Rule_Modals"].sum(),
            df["Rule_Verbs"].sum(),
            df["Rule_Nouns"].sum(),
            df["Rule_Adjectives"].sum(),
            df["Rule_Adverbs"].sum(),
            df["Rule_Time"].sum()
        ]
    })

    DataProcessing.save_to_file(
        metrics_summary_df,
        path=output_dir,
        prefix="metrics_summary",
        save_file_type="csv",
        include_version=False
    )

    DataProcessing.save_to_file(
        summary_df,
        path=output_dir,
        prefix="rule_summary",
        save_file_type="csv",
        include_version=False
    )

    DataProcessing.save_to_file(
        df,
        path=output_dir,
        prefix="future_reference_sentences",
        save_file_type="csv",
        include_version=False
    )

    distribution_df = (
        create_distribution(df)
    )

    DataProcessing.save_to_file(
        distribution_df,
        path=output_dir,
        prefix="distribution_all",
        save_file_type="csv",
        include_version=False
    )

    print("\n✓ Future Reference Baseline Complete")
    print("✓ Future vs Non-Future Classification")
    print("✓ Category Distributions Saved")