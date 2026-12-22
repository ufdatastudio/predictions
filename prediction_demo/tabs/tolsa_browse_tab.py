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
#  TOLSA browsing – card view with filtering, correctness, voting
# ------------------------------------------------------------------
def tolsa_browse():
    """View TOLSA predictions as cards with filters and votes."""
    st.title("TOLSA – Prediction Card Browser")

    # --------------------------------------------------------------
    # 0️⃣  Common helpers & state initialisation
    # --------------------------------------------------------------
    if "like_counts"    not in st.session_state:
        st.session_state.like_counts    = {}  # {row_index: int}
    if "dislike_counts" not in st.session_state:
        st.session_state.dislike_counts = {}  # {row_index: int}
    if "selected_row"   not in st.session_state:
        st.session_state.selected_row   = None

    # --------------------------------------------------------------
    # 1️⃣  File upload
    # --------------------------------------------------------------
    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type="csv",
        help=(
            "CSV *must* contain the columns: "
            "`Base Sentence`, `Target`, `Outcome`, `Source`, `Date`."
        ),
    )
    if uploaded_file is None:
        st.info("📤 Drag or click to upload a CSV file.")
        return

    # --------------------------------------------------------------
    # 2️⃣  Read the data, normalise & initialise missing columns
    # --------------------------------------------------------------
    df = pd.read_csv(uploaded_file)

    # required column names (case‑insensitive)
    req = {"Base Sentence", "Target", "Outcome", "Source", "Date"}
    missing = req.difference(set(df.columns.str.strip()))
    if missing:
        st.error(f"CSV is missing the following columns: {', '.join(missing)}")
        return

    # Ensure the four tag columns contain strings (no NaNs)
    for col in ["Target", "Outcome", "Source", "Date"]:
        df[col] = df[col].astype(str).str.strip().replace(r"^$", pd.NA, regex=True)

    # Guarantee a “Correctness” column – default “Unverified”
    if "Correctness" not in df.columns:
        df["Correctness"] = "Unverified"

    # --------------------------------------------------------------
    # 3️⃣  Filter controls
    # --------------------------------------------------------------
    st.sidebar.header("Filter & Preferences")
    tag_cols     = ["Target", "Outcome", "Source", "Date"]
    selected_tags = st.sidebar.multiselect(
        "Show only rows *with* these tags",
        options=tag_cols,
        default=tag_cols,
    )
    print(selected_tags)
    show_unverified = st.sidebar.checkbox("Show only Unverified predictions")

    # Apply the filters
    df_filtered = df.copy()

    # 1.  Keep rows that have a value (not NaN, not an empty string) in *every*
    #    column that the user selected via the sidebar multiselect.
    if selected_tags:
        # Boolean mask: True for rows where all selected columns are non‑empty
        non_empty_mask = (
            df_filtered[selected_tags]
            .applymap(lambda v: pd.notna(v) and str(v).strip() != "")   # each cell
            .all(axis=1)                                               # all columns
        )
        df_filtered = df_filtered[non_empty_mask]

    # 2.  Optionally filter to "Unverified" predictions only
    if show_unverified:
        df_filtered = df_filtered[
            df_filtered["Correctness"].astype(str).str.contains("Unverified", na=False)
        ]
    
    # --------------------------------------------------------------
    # 4️⃣  Optional “Export” button (current view -> CSV)
    # --------------------------------------------------------------
    csv_path = st.sidebar.button("Export current view as CSV")
    if csv_path:
        # We also export the vote counts that live in the session state
        counts_df = pd.DataFrame(
            {
                "row_index": list(df_filtered.index),
                "likes":   df_filtered.index.map(lambda i: st.session_state.like_counts.get(i, 0)),
                "dislikes":df_filtered.index.map(lambda i: st.session_state.dislike_counts.get(i, 0)),
            }
        )
        export_df = df_filtered.copy()
        export_df = export_df.merge(counts_df, on="row_index", how="left")
        csv = export_df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="tolsa_filtered.csv",
            mime="text/csv",
        )

    # --------------------------------------------------------------
    # 5️⃣  Render cards in a 3‑column masonry grid
    # --------------------------------------------------------------
    st.markdown(f"### 📁 Card view – {len(df_filtered)} items shown")
    cols = st.columns(3)

    card_style = (
        "border:1px solid #ddd; border-radius:6px; "
        "padding:8px; margin:6px; background:white; "
        "box-shadow: 0 2px 4px rgba(0,0,0,0.05);"
    )
    badge_style = (
        "padding:2px 6px; border-radius:3px; font-size:12px; "
        "margin-right:4px; vertical-align:middle;"
    )
    # Badge colours
    tag_colours = {
        "Target":  "#7aecec",
        "Outcome": "#ff9561",
        "Source":  "#bfeeb7",
        "Date":    "#feca74",
    }

    for idx, row in df_filtered.iterrows():
        with cols[idx % 3]:
            # snippet
            snippet = row["Base Sentence"][:70]
            if len(row["Base Sentence"]) > 70:
                snippet += "…"

            # badges
            badges = ""
            for t in ["Target", "Outcome", "Source", "Date"]:
                v = row[t]
                if pd.isna(v) or v == "":
                    badge_css = f"{badge_style} background:#eee; color:#555;"
                else:
                    badge_css = f"{badge_style} background:{tag_colours[t]}; color:black;"
                badges += f'<span style="{badge_css}">{v}</span>'

            # correctness badge
            if row["Correctness"] == "Verified":
                corr_css = f"{badge_style} background:#c8e6c9; color:#2e7d32;"
                corr_text = "✅ Verified"
            else:
                corr_css = f"{badge_style} background:#ffcdd2; color:#c62828;"
                corr_text = "❌ Unverified"

            corr_badge = f'<span style="{corr_css}">{corr_text}</span>'

            # vote counts
            like_cnt   = st.session_state.like_counts.get(idx, 0)
            dislike_cnt= st.session_state.dislike_counts.get(idx, 0)

            st.markdown(
                f"""
                <div style="{card_style}">
                    <strong>{snippet}</strong><br>
                    {corr_badge} {badges}<br>
                    👍 {like_cnt}   👎 {dislike_cnt}<br>
                    <button onclick="toggleDetails('{idx}')"
                        style="margin-top:4px; cursor:pointer; font-size: 14px;">
                        Details
                    </button>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Standard Streamlit buttons to record votes
            if st.button("👍 Like", key=f"like_{idx}"):
                st.session_state.like_counts[idx] = like_cnt + 1
                st.experimental_rerun()          # refresh the UI
            if st.button("👎 Dislike", key=f"dislike_{idx}"):
                st.session_state.dislike_counts[idx] = dislike_cnt + 1
                st.experimental_rerun()

            # Make the card’s index selectable for detail view
            if st.button("Details", key=f"detail_{idx}"):
                st.session_state.selected_row = idx

    # --------------------------------------------------------------
    # 6️⃣  Detail panel (sidebar)
    # --------------------------------------------------------------
    st.sidebar.title("📝 Details")
    if st.session_state.selected_row is not None:
        row = df_filtered.loc[st.session_state.selected_row]
        st.sidebar.markdown(f"### {row['Base Sentence']}")
        st.sidebar.markdown(f"**Target :** {row['Target']}")
        st.sidebar.markdown(f"**Outcome:** {row['Outcome']}")
        st.sidebar.markdown(f"**Source :** {row['Source']}")
        st.sidebar.markdown(f"**Date   :** {row['Date']}")
        st.sidebar.markdown(f"**Correctness:** {row['Correctness']}")

        # show current vote totals
        like_c   = st.session_state.like_counts.get(st.session_state.selected_row, 0)
        dislike_c= st.session_state.dislike_counts.get(st.session_state.selected_row, 0)
        st.sidebar.markdown(f"👍 {like_c} 👎 {dislike_c}")

        if "comments" in row:
            st.sidebar.markdown(f"**Comments :** {row['comments']}")

    else:
        st.sidebar.info("Click a card’s *Details* button to reveal full information.")