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

from tabs.training_tab import training_tab
from tabs.evaluation_tab import evaluation_tab
from tabs.inference_tab import inference_tab
from tabs.batch_tab import batch_processing_tab
from tabs.youtube_tab import youtube_video_process_tab
from tabs.cluster_tab import cluster_tab
from tabs.tolsa_browse_tab import tolsa_browse


def init_session_state():
    """Initialize session state variables."""
    if "logs" not in st.session_state:
        st.session_state.logs = []
    if "log_handler_added" not in st.session_state:
        st.session_state.log_handler_added = False


def add_log(message: str, level: str = "INFO"):
    """Add a log message to session state."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{timestamp}] {level}: {message}")
    if len(st.session_state.logs) > 500:
        st.session_state.logs = st.session_state.logs[-500:]


def setup_logging():
    """Setup loguru to capture logs for display."""
    if not st.session_state.log_handler_added:
        def streamlit_sink(message):
            record = message.record
            add_log(record["message"], record["level"].name)

        logger.add(streamlit_sink, format="{message}", level="DEBUG")
        st.session_state.log_handler_added = True


def clear_logs():
    """Clear all logs."""
    st.session_state.logs = []


PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "tagging" / "official"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"


ENTITY_COLORS = {
    "TOLSA Target": "#F8E1CC",
    "TOLSA Outcome": "#F4ECC8",
    "TOLSA Source": "#FAE2F4",
    "TOLSA dAte": "#E8DDF7",
}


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


def render_entities_html(text: str, entities: list[dict]) -> str:
    """Render entities as HTML using SpaCy displacy."""
    doc_data = {
        "text": text,
        "ents": [
            {"start": e["start_char"], "end": e["end_char"], "label": e["label"]}
            for e in entities
        ],
        "title": None,
    }
    options = {"ents": ENTITY_LABELS, "colors": ENTITY_COLORS}
    return displacy.render(doc_data, style="ent", manual=True, options=options)


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Demo: TOLSA",
        page_icon="🔜",
        layout="wide",
    )

    init_session_state()
    setup_logging()

    st.title("Demo: TOLSA")
    st.markdown(
        "Train your own models to detect and classify prediction components in text."
    )

    st.sidebar.header("About")
    st.sidebar.markdown(
        """
        **TOLSA Components:**

        | Tag | Definition | Characteristics |
        | --- | --- | --- |
        | **Target** | The topic to which the measurable Outcome applies when put forth. | Entity, event, or location. May refer to people (name, title, profile), organizations, named events, cities, regions, states, countries, or geographic areas. |
        | **Outcome** | The measure applied to the Target, whose correctness remains unknown at the time of declaration. | Attribute, metric, or slope. |
        | **Source** | The declaring entity. | Person or organization. May be identified by name, title, profile, role, or affiliated institution. |
        | **Date** | The declaration and/or expected fruition timing, populated only when explicitly expressed in the text. | Declaration date and/or fruition date. May be expressed as absolute dates, relative dates, durations, deadlines, quarters, years, or keyword temporal expressions (e.g., _next year_, _upcoming_, _tomorrow_). |

        **Classification:**

        | Type | Description |
        | --- | --- |
        | **Full** | All 4 components present |
        | **Partial** | Some components present |
        | **Not a Prediction** | No components found |
        """
    )

    st.sidebar.header("Logs")
    if st.sidebar.button("Clear Logs"):
        clear_logs()
        st.rerun()

    with st.sidebar.expander("View Logs", expanded=False):
        if st.session_state.logs:
            log_text = "\n".join(reversed(st.session_state.logs[-100:]))
            st.code(log_text, language="text")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "1. Train Model",
        "2. Evaluate Model",
        "3. Inference-Single Example",
        "4. Inference-Batch Processing",
        "5. Inference-Text from YouTube Video",
        "6. Semantically Cluster",
        "7. Browse TOLSAs"
    ])

    with tab1:
        training_tab()
        
    with tab2:
       evaluation_tab()

    with tab3:
        inference_tab()

    with tab4:
        batch_processing_tab()

    with tab5:
        youtube_video_process_tab()

    with tab6:
        cluster_tab()

    with tab7:
        tolsa_browse()

if __name__ == "__main__":
    main()
