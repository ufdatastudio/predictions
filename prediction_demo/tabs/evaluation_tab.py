"""
Streamlit interface for Prediction NER Demo.

Provides tabs for inference, training, evaluation, and batch processing.
"""
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path for direct script execution
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt

from loguru import logger
from spacy import displacy
from youtube_transcript_api import YouTubeTranscriptApi

from sklearn.manifold import TSNE
from sklearn.cluster import KMeans



from prediction_demo.data.data_loader import get_data_stats, ENTITY_LABELS
from prediction_demo.models.prediction_ner import PredictionNER
from prediction_demo.models.prediction_classifier import (
    PredictionClassifier,
    PredictionType,
)
from prediction_demo.training.trainer import Trainer, TrainingConfig
from feature_extraction import SentenceTransformerFeatureExtraction


PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "tagging" / "official"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"

def get_available_models() -> dict[str, Path]:
    """Get dictionary of available trained models."""
    models = {}
    if MODELS_DIR.exists():
        for model_dir in MODELS_DIR.iterdir():
            if model_dir.is_dir():
                best_path = model_dir / "model-best"
                last_path = model_dir / "model-last"
                if best_path.exists():
                    models[model_dir.name] = best_path
                elif last_path.exists():
                    models[model_dir.name] = last_path
    return models


def evaluation_tab():
    """Evaluation tab for model comparison."""
    st.header("Model Evaluation")

    available_models = get_available_models()

    if not available_models:
        st.warning("No trained models found. Train a model first.")
        return

    selected_models = st.multiselect(
        "Select models to evaluate",
        options=list(available_models.keys()),
        default=list(available_models.keys())[:2] if len(available_models) >= 2 else list(available_models.keys()),
    )

    if st.button("Evaluate", type="primary") and selected_models:
        trainer = Trainer(data_dir=DATA_DIR, output_dir=OUTPUT_DIR)

        results = {}
        progress = st.progress(0)

        for i, model_name in enumerate(selected_models):
            st.text(f"Evaluating {model_name}...")
            model_path = available_models[model_name]
            results[model_name] = trainer.evaluate(model_path)
            progress.progress((i + 1) / len(selected_models))

        st.subheader("Overall Metrics")
        metrics_data = []
        for name, result in results.items():
            metrics_data.append({
                "Model": name,
                "F1": f"{result.overall_f1:.2%}",
                "Precision": f"{result.overall_precision:.2%}",
                "Recall": f"{result.overall_recall:.2%}",
            })
        st.table(pd.DataFrame(metrics_data))

        st.subheader("Per-Entity Metrics")
        for model_name, result in results.items():
            with st.expander(f"{model_name} - Entity Breakdown"):
                entity_data = []
                for label, scores in result.per_entity_scores.items():
                    entity_data.append({
                        "Entity": label,
                        "F1": f"{scores['f1']:.2%}",
                        "Precision": f"{scores['precision']:.2%}",
                        "Recall": f"{scores['recall']:.2%}",
                    })
                st.table(pd.DataFrame(entity_data))

