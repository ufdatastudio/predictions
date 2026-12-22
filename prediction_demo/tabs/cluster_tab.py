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
#  Cluster tab – user‑defined number of points per cluster
# ------------------------------------------------------------------
def cluster_tab():
    """Display up to N points per cluster when 'All clusters' is selected.
       Selecting a single cluster shows all its points."""
    st.header("Textual Clustering Demo")

    # ------------------------------------------------------------------
    # 1️⃣  Upload File
    # ------------------------------------------------------------------
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type="csv",
        help="CSV must contain a text column (and optionally a binary label)."
    )
    if not uploaded_file:
        st.info("📥 Select a file to begin.")
        return

    df_raw = pd.read_csv(uploaded_file)
    st.success(f"✅ Loaded **{len(df_raw)}** rows.")

    # ------------------------------------------------------------------
    # 2️⃣  Column & parameter selection
    # ------------------------------------------------------------------
    st.subheader("Select columns & parameters")

    default_text = "Base Sentence" if "Base Sentence" in df_raw.columns else df_raw.columns[0]
    text_col = st.selectbox(
        "Text column", options=df_raw.columns.tolist(),
        index=df_raw.columns.get_loc(default_text)
    )

    label_col = st.selectbox(
        "Label column (optional)",
        options=["⌀ none ⌀"] + df_raw.columns.tolist(),
        index=0
    )
    if label_col == "⌀ none ⌀":
        label_col = None

    # Optional label filter
    filter_by_label = False
    label_value = 1
    if label_col:
        filter_by_label = st.checkbox("Apply label filter", value=False)
        if filter_by_label:
            label_value = st.radio(
                "Label value to keep",
                options=[0, 1],
                index=1,
                format_func=lambda x: f"'{x}'"
            )

    n_clusters = st.slider("Number of clusters (k)", 2, 12, 4, step=1)
    max_rows = st.number_input(
        "Max rows for data table (0 = all)",
        min_value=0,
        max_value=len(df_raw),
        value=0,
        step=100,
    )

    # Slider for number of points per cluster when all clusters are shown
    points_per_cluster = st.slider(
        "Points per cluster (when showing all)",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    # ------------------------------------------------------------------
    # 3️⃣  Filter data if requested
    # ------------------------------------------------------------------
    df_work = df_raw.copy()
    if filter_by_label and label_col:
        df_work = df_work[df_work[label_col] == label_value]
        st.info(f"✔️ Filtered to **{len(df_work)}** rows with {label_col} == {label_value}.")

    # ------------------------------------------------------------------
    # 4️⃣  Sentence embeddings
    # ------------------------------------------------------------------
    st.subheader("Generating sentence embeddings")
    with st.spinner("Embedding sentences…"):
        st_fe = SentenceTransformerFeatureExtraction(df_work, text_col)
        embeddings_df = st_fe.sentence_embeddings_extraction(attach_to_df=True)

    data_for_cluster = embeddings_df[[text_col, "Base Sentence Embedding"]]
    if label_col:
        data_for_cluster[label_col] = df_work[label_col].values
    X = np.vstack(data_for_cluster["Base Sentence Embedding"].to_numpy())

    # ------------------------------------------------------------------
    # 5️⃣  K‑Means + t‑SNE
    # ------------------------------------------------------------------
    st.subheader("Clustering with K‑Means & t‑SNE")
    with st.spinner("Running K‑Means + t‑SNE…"):
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto").fit(X)
        labels = kmeans.labels_
        tsne = TSNE(
            n_components=2,
            learning_rate="auto",
            init="random",
            perplexity=5,
            random_state=0,
        ).fit_transform(X)

    cluster_df = data_for_cluster.copy()
    cluster_df["Cluster"] = labels
    cluster_df["tSNE_1"] = tsne[:, 0]
    cluster_df["tSNE_2"] = tsne[:, 1]
    cluster_df = cluster_df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 6️⃣  Cluster selector
    # ------------------------------------------------------------------
    st.subheader("Cluster selector")
    all_clusters = sorted(cluster_df["Cluster"].unique())
    selector_opts = ["All clusters"] + [f"Cluster {c}" for c in all_clusters]
    selected_cluster = st.selectbox("Show", options=selector_opts, index=0)

    # Build plot and table content
    if selected_cluster == "All clusters":
        # Take the defined number of points from each cluster
        plot_rows = []
        for c in all_clusters:
            plot_rows.extend(cluster_df[cluster_df["Cluster"] == c].head(points_per_cluster).index.tolist())
        plot_df = cluster_df.loc[plot_rows].copy()
        table_df = cluster_df
    else:
        chosen = int(selected_cluster.split()[-1])
        plot_df = cluster_df[cluster_df["Cluster"] == chosen].copy()
        table_df = plot_df.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Render 8‑col plot & 4‑col table
    # ------------------------------------------------------------------
    col_plot, col_tbl = st.columns([8, 4])

    with col_plot:
        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(
            plot_df["tSNE_1"],
            plot_df["tSNE_2"],
            c=plot_df["Cluster"],
            cmap="viridis",
            s=120,
            alpha=0.7,
            edgecolor="k",
        )
        for i, (x, y) in enumerate(zip(plot_df["tSNE_1"], plot_df["tSNE_2"])):
            txt = plot_df.iloc[i][text_col]
            if isinstance(txt, str) and len(txt) > 30:
                txt = txt[:30] + "…"
            ax.annotate(txt, (x, y), fontsize=7, alpha=0.6, rotation=45)

        ax.set_title(f"K‑Means (k={n_clusters}) + t‑SNE")
        ax.set_xlabel("t‑SNE 1")
        ax.set_ylabel("t‑SNE 2")
        plt.colorbar(scatter, ax=ax, label="Cluster")
        st.pyplot(fig)

    with col_tbl:
        st.subheader("Cluster DataFrame")
        if max_rows > 0:
            st.dataframe(table_df.head(max_rows), height=600)
        else:
            st.dataframe(table_df, height=600)

