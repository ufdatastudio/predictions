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



def inference_tab():
    """Inference tab for single text analysis."""
    st.header("Prediction Entity Detection")

    available_models = get_available_models()

    col1, col2 = st.columns([3, 1])
    with col1:
        if available_models:
            model_choice = st.selectbox(
                "Select Model",
                options=["No model (blank)"] + list(available_models.keys()),
                index=0,
            )
        else:
            model_choice = "No model (blank)"
            st.info("No trained models found. Train a model in the Training tab.")

    model_path = None
    if model_choice != "No model (blank)" and model_choice in available_models:
        model_path = str(available_models[model_choice])

    ner_model = load_ner_model(model_path)
    classifier = PredictionClassifier(ner_model)

    sample_texts = [
        "Morgan Stanley predicts that on September 15, 2025, the S&P 500 composite index will likely rise.",
        "Goldman Sachs speculates that the operating cash flow at Microsoft will likely increase.",
        "The Federal Reserve expects inflation to decrease by next year.",
        "According to Apple, the projected revenue at Amazon will likely fall in Q4 2026.",
        'By January 1st, 2037, Tesla will have been the first company with 1 million vehicles that are capable of SAE Level 4 autonomy on over 90% of public roads in the contiguous United States, with human-level safety or better, and this capability will be usable by the general public commercially.',
        'No Republican will be President of the USA before December 30, 2039.',
        'By the year 2030, there will be successful re-produced or remastered versions of 1990s "classic" movies which replace main characters with Meme Characters or amusing replacements of the original starring characters such as such as cats, other animals or non-human entities.',
        'A manned mission to Mars will be underway or will have actually arrived there by the time Long Bets posts Prediction 1000.',
    ]

    selected_sample = st.selectbox(
        "Try a sample",
        options=["Custom input"] + sample_texts,
        index=0,
    )

    if selected_sample == "Custom input":
        text_input = st.text_area(
            "Enter text to analyze",
            height=100,
            placeholder="Enter a prediction statement...",
        )
    else:
        text_input = st.text_area(
            "Enter text to analyze",
            value=selected_sample,
            height=100,
        )

    if st.button("Analyze", type="primary") and text_input:
        with st.spinner("Analyzing..."):
            result = classifier.classify(text_input)

        st.subheader("Entity Visualization")
        if result.ner_result and result.ner_result.entities:
            entities_data = [e.to_dict() for e in result.ner_result.entities]
            html = render_entities_html(text_input, entities_data)
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.info("No entities detected")

        st.subheader("Classification Result")
        col1, col2, col3 = st.columns(3)

        with col1:
            pred_type = result.prediction_type.value.replace("_", " ").title()
            if result.prediction_type == PredictionType.FULL:
                st.success(f"Type: {pred_type}")
            elif result.prediction_type == PredictionType.PARTIAL:
                st.warning(f"Type: {pred_type}")
            else:
                st.error(f"Type: {pred_type}")

        with col2:
            st.metric(
                "Components Found",
                f"{result.components.component_count}/4",
            )

        with col3:
            st.metric(
                "Confidence",
                f"{result.confidence_score:.0%}",
            )

        st.subheader("Extracted Components")
        components = result.components

        comp_data = {
            "Component": ["Source (p_s)", "Target (p_t)", "Date (p_d)", "Outcome (p_o)"],
            "Value": [
                components.source or "-",
                components.target or "-",
                components.date or "-",
                components.outcome or "-",
            ],
            "Status": [
                "Found" if components.source else "Missing",
                "Found" if components.target else "Missing",
                "Found" if components.date else "Missing",
                "Found" if components.outcome else "Missing",
            ],
        }
        st.table(pd.DataFrame(comp_data))

