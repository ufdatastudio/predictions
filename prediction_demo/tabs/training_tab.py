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

def check_spacy_transformers_available() -> bool:
    """Check if spacy-transformers is installed."""
    try:
        import spacy_transformers
        return True
    except ImportError:
        return False



def add_log(message: str, level: str = "INFO"):
    """Add a log message to session state."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{timestamp}] {level}: {message}")
    if len(st.session_state.logs) > 500:
        st.session_state.logs = st.session_state.logs[-500:]



SPACY_TRANSFORMERS_AVAILABLE = check_spacy_transformers_available()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "tagging" / "official"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"

def training_tab():
    """Training tab for model training."""
    st.header("Model Training")

    col1, col2 = st.columns(2)

    with col1:
        if SPACY_TRANSFORMERS_AVAILABLE:
            model_type = st.selectbox(
                "Model Type",
                options=["cnn", "transformer"],
                index=0,
                help="CNN is faster, Transformer has higher accuracy",
            )
        else:
            model_type = st.selectbox(
                "Model Type",
                options=["cnn"],
                index=0,
                help="CNN model (transformer requires spacy-transformers)",
            )
            st.caption(
                "Transformer model unavailable. Install with: "
                "`uv add spacy-transformers` (requires transformers<4.50)"
            )

    with col2:
        max_steps = st.number_input(
            "Max Training Steps",
            min_value=100,
            max_value=50000,
            value=5000,
            step=500,
        )

    model_name = st.text_input(
        "Model Name (optional)",
        value="",
        placeholder="Leave empty for auto-generated name",
        help="Custom name for the model. If empty, generates: prediction_ner_{type}_{timestamp}",
    )

    with st.expander("Advanced Settings"):
        col1, col2 = st.columns(2)
        with col1:
            dropout = st.slider("Dropout", 0.0, 0.5, 0.1, 0.05)
            learning_rate = st.number_input(
                "Learning Rate",
                min_value=0.00001,
                max_value=0.001,
                value=0.00005,
                format="%.5f",
            )
        with col2:
            eval_frequency = st.number_input(
                "Eval Frequency",
                min_value=50,
                max_value=1000,
                value=200,
            )
            patience = st.number_input(
                "Patience",
                min_value=100,
                max_value=5000,
                value=1600,
            )

    use_gpu = st.checkbox("Use GPU (if available)", value=False)

    st.divider()
    enable_grid_search = st.checkbox(
        "Enable Grid Search",
        value=False,
        help="Train multiple models with different hyperparameters",
    )

    if enable_grid_search:
        st.subheader("Grid Search Configuration")
        st.caption("Select multiple values for each parameter to search over.")

        grid_col1, grid_col2 = st.columns(2)
        with grid_col1:
            grid_dropout = st.multiselect(
                "Dropout Values",
                options=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3],
                default=[0.1],
            )
            grid_learning_rate = st.multiselect(
                "Learning Rate Values",
                options=[0.00001, 0.00005, 0.0001, 0.0005, 0.001],
                default=[0.00005],
                format_func=lambda x: f"{x:.5f}",
            )
        with grid_col2:
            grid_max_steps = st.multiselect(
                "Max Steps Values",
                options=[1000, 2000, 5000, 10000, 20000],
                default=[5000],
            )
            grid_batch_size = st.multiselect(
                "Batch Size Values",
                options=[100, 500, 1000, 2000],
                default=[1000],
            )

        total_combinations = (
            len(grid_dropout) * len(grid_learning_rate) *
            len(grid_max_steps) * len(grid_batch_size)
        )
        st.info(f"Total configurations to train: {total_combinations}")

    if DATA_DIR.exists():
        st.subheader("Data Statistics")
        stats = get_data_stats(DATA_DIR / "train")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Sentences", stats["total_sentences"])
        with col2:
            st.metric("Tokens", stats["total_tokens"])
        with col3:
            total_ents = sum(stats["entity_counts"].values())
            st.metric("Entities", total_ents)
    else:
        st.warning(f"Training data not found at {DATA_DIR}")

    if enable_grid_search:
        if st.button("Start Grid Search", type="primary"):
            param_grid = {
                "dropout": grid_dropout,
                "learning_rate": grid_learning_rate,
                "max_steps": grid_max_steps,
                "batch_size": grid_batch_size,
            }

            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(message: str, progress: float):
                progress_bar.progress(min(progress, 1.0))
                status_text.text(message)

            trainer = Trainer(
                data_dir=DATA_DIR,
                output_dir=OUTPUT_DIR,
                progress_callback=progress_callback,
            )

            base_config = TrainingConfig(
                model_type=model_type,
                eval_frequency=eval_frequency,
                patience=patience,
                use_gpu=use_gpu,
            )

            prefix = model_name if model_name else "grid_search"

            with st.spinner("Grid search in progress..."):
                try:
                    add_log(f"Starting grid search with {total_combinations} configurations", "INFO")
                    results = trainer.grid_search(
                        param_grid=param_grid,
                        base_config=base_config,
                        model_name_prefix=prefix,
                    )

                    if results:
                        from prediction_demo.training.trainer import GridSearchResult
                        grid_result = GridSearchResult.from_results(results)

                        st.success(f"Grid search complete! {len(results)} models trained.")
                        add_log(f"Grid search complete! Best F1: {grid_result.best_result.best_score:.2%}", "INFO")

                        st.subheader("Results Summary")
                        st.dataframe(grid_result.summary_df)

                        if grid_result.best_config:
                            st.subheader("Best Configuration")
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Best F1", f"{grid_result.best_result.best_score:.2%}")
                            with col2:
                                st.metric("Dropout", grid_result.best_config.dropout)
                            with col3:
                                st.metric("Learning Rate", f"{grid_result.best_config.learning_rate:.5f}")
                            with col4:
                                st.metric("Max Steps", grid_result.best_config.max_steps)

                        st.cache_resource.clear()
                    else:
                        st.error("No successful training runs in grid search.")

                except Exception as e:
                    error_msg = str(e)
                    add_log(f"Grid search failed: {error_msg}", "ERROR")
                    st.error("Grid search failed!")
                    with st.expander("Error Details", expanded=True):
                        st.code(error_msg, language="text")
    else:
        if st.button("Start Training", type="primary"):
            config = TrainingConfig(
                model_type=model_type,
                model_name=model_name if model_name else None,
                max_steps=max_steps,
                dropout=dropout,
                learning_rate=learning_rate,
                eval_frequency=eval_frequency,
                patience=patience,
                use_gpu=use_gpu,
            )

            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(message: str, progress: float):
                progress_bar.progress(progress)
                status_text.text(message)

            trainer = Trainer(
                data_dir=DATA_DIR,
                output_dir=OUTPUT_DIR,
                progress_callback=progress_callback,
            )

            with st.spinner("Training in progress..."):
                try:
                    add_log(f"Starting {model_type} training with {max_steps} steps", "INFO")
                    result = trainer.train(config)

                    st.success("Training complete!")
                    add_log(f"Training complete! Best F1: {result.best_score:.2%}", "INFO")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Best F1 Score", f"{result.best_score:.2%}")
                    with col2:
                        st.metric("Training Time", f"{result.train_time:.1f}s")
                    with col3:
                        st.metric("Model Path", str(result.model_path.name))

                    st.cache_resource.clear()

                except Exception as e:
                    error_msg = str(e)
                    add_log(f"Training failed: {error_msg}", "ERROR")
                    st.error("Training failed!")
                    with st.expander("Error Details", expanded=True):
                        st.code(error_msg, language="text")

