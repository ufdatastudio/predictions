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

# ------------------------------------------------------------------
# Helper: render a tiny “card” for a single row
# ------------------------------------------------------------------
def _render_card(row_idx: int, row: pd.Series):
    """
    Shows a card inside a column.  The card contains:
    • A truncated snippet of the prediction text
    • The source
    • Tag‑like views of target, outcome, and date
    • A “Details” button that remembers the index that was clicked.
    """
    col = st.column,  # this is inside the loop – we already have a Column object

    # Header snippet
    snippet = row["Base Sentence"][:70] + ("…" if len(row["Base Sentence"]) > 70 else "")

    # Tag styling – just plain coloured badges
    tag_style = "padding: 3px 6px; border-radius: 3px; font-size: 12px;"

    target_badge  = f'<span style="{tag_style} background:#7aecec;color:black">{row["Target"]}</span>'
    outcome_badge = f'<span style="{tag_style} background:#ff9561;color:white">{row["Outcome"]}</span>'
    source_tag    = f'<span style="{tag_style} background:#bfeeb7;color:black">{row["Source"]}</span>'
    date_badge    = f'<span style="{tag_style} background:#feca74;color:black">{row["Date"]}</span>'

    with col:
        st.markdown(
            f"""
            <div style="
                border:1px solid #ddd;
                border-radius:6px;
                padding:8px;
                margin:6px;
                background:white;
                box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            ">
                <strong>{snippet}</strong><br>
                {source_tag}<br>
                {target_badge} {outcome_badge} {date_badge}<br>
                <button onclick="toggleDetails('{row_idx}')"
                    style="margin-top:6px;margin-right:6px;cursor:pointer;">
                    Details
                </button>
            </div>
            """,
            unsafe_allow_html=True
        )
        # We use a normal Streamlit button that will set our session variable
        if st.button("Details", key=f"details_{row_idx}"):
            st.session_state.selected_row = row_idx

# ------------------------------------------------------------------
#  Main function that the app will call
# ------------------------------------------------------------------
def tolsa_browse():
    """
    1️⃣  Upload a CSV
    2️⃣  Show a grid of cards
    3️⃣  Open a side‑panel (the Streamlit sidebar) when a card is clicked
    
    Supports any number of columns – the only required ones are listed below.
    """
    st.title("TOLSA – Prediction Card Browser")

    # ------------------------------ 1️⃣  File upload ------------------------------
    uploaded_file = st.file_uploader(
        "Upload your CSV",
        type="csv",
        help="CSV must contain: text, source, target, outcome, date"
    )
    if uploaded_file is None:
        st.info("📤 Drag or click to upload a CSV file.")
        return

    # Read the file into a dataframe
    df = pd.read_csv(uploaded_file)

    required = {"Base Sentence", "Target", "Outcome", "Source", "Date"}
    if not required.issubset(df.columns):
        st.error(f"CSV must have columns: {', '.join(required)}")
        return

    # Keep showing the latest selection
    if "selected_row" not in st.session_state:
        st.session_state.selected_row = None

    # ------------------------------ 2️⃣  Render cards ------------------------------
    st.markdown("## 📁 Card view")
    cols = st.columns(3)                     # masonry: 3 cards per row
    for idx, row in df.iterrows():
        with cols[idx % 3]:
            # Header snippet
            snippet = row["Base Sentence"][:70] + ("…" if len(row["Base Sentence"]) > 70 else "")
            # Tag badges
            style = ("padding:3px 6px; border-radius:3px; font-size:12px;")
            target = f'<span style="{style} background:#7aecec;color:black">{row["Target"]}</span>'
            outcome= f'<span style="{style} background:#ff9561;color:white">{row["Outcome"]}</span>'
            source = f'<span style="{style} background:#bfeeb7;color:black">{row["Source"]}</span>'
            date   = f'<span style="{style} background:#feca74;color:black">{row["Date"]}</span>'

            st.markdown(
                f"""
                <div style="
                    border:1px solid #ddd;
                    border-radius:6px;
                    padding:8px;
                    margin:6px;
                    background:white;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                ">
                    <strong>{snippet}</strong><br>
                    {source}<br>
                    {target} {outcome} {date}<br>
                    <button onclick="toggleDetails('{idx}')"
                        style="margin-top:6px;margin-right:6px;cursor:pointer;">
                        Details
                    </button>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Details", key=f"btn_{idx}"):
                st.session_state.selected_row = idx

    # ------------------------------ 3️⃣  Detail panel ------------------------------
    st.sidebar.title("📝 Details")
    if st.session_state.selected_row is not None:
        row = df.iloc[st.session_state.selected_row]
        st.sidebar.markdown(f"### {row['Base Sentence']}")
        st.sidebar.markdown(f"**Target :** {row['Target']}")
        st.sidebar.markdown(f"**Outcome:** {row['Outcome']}")
        st.sidebar.markdown(f"**Source :** {row['Source']}")
        st.sidebar.markdown(f"**Date   :** {row['Date']}")
        # add whatever metadata you wish e.g. provenance, links, etc.
        if "comments" in row:
            st.sidebar.markdown(f"**Comments :** {row['comments']}")
    else:
        st.sidebar.info("Click a card to see details.")