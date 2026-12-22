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

@st.cache_resource
def load_ner_model(model_path: str | None) -> PredictionNER:
    """Load NER model with caching."""
    if model_path and Path(model_path).exists():
        return PredictionNER(model_path)
    return PredictionNER()

def batch_processing_tab():
    """Batch processing tab for CSV upload."""
    st.header("Batch Processing")

    available_models = get_available_models()

    if available_models:
        model_choice = st.selectbox(
            "Select Model",
            options=["No model (blank)"] + list(available_models.keys()),
            index=0,
            key="batch_model",
        )
    else:
        model_choice = "No model (blank)"
        st.info("No trained models found. Train a model in the Training tab.")

    model_path = None
    if model_choice != "No model (blank)" and model_choice in available_models:
        model_path = str(available_models[model_choice])

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:")
        st.dataframe(df.head())

        text_column = st.selectbox(
            "Select text column",
            options=df.columns.tolist(),
        )

        if st.button("Process", type="primary"):
            ner_model = load_ner_model(model_path)
            classifier = PredictionClassifier(ner_model)

            texts = df[text_column].tolist()

            progress = st.progress(0)
            results = []

            for i, text in enumerate(texts):
                result = classifier.classify(str(text))
                results.append({
                    "text": text,
                    "prediction_type": result.prediction_type.value,
                    "source": result.components.source or "",
                    "target": result.components.target or "",
                    "date": result.components.date or "",
                    "outcome": result.components.outcome or "",
                    "components_found": result.components.component_count,
                    "confidence": result.confidence_score,
                })
                progress.progress((i + 1) / len(texts))

            results_df = pd.DataFrame(results)
            st.success(f"Processed {len(results)} texts")

            st.subheader("Results Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                full_count = sum(1 for r in results if r["prediction_type"] == "full")
                st.metric("Full Predictions", full_count)
            with col2:
                partial_count = sum(1 for r in results if r["prediction_type"] == "partial")
                st.metric("Partial Predictions", partial_count)
            with col3:
                none_count = sum(1 for r in results if r["prediction_type"] == "not_a_prediction")
                st.metric("Not Predictions", none_count)

            st.subheader("Processed Data")
            st.dataframe(results_df)

            csv = results_df.to_csv(index=False)
            st.download_button(
                "Download Results",
                csv,
                "prediction_results.csv",
                "text/csv",
                key="download-csv",
            )

