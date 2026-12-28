import os
import sys
import argparse
import pandas as pd
import torch
from tqdm.auto import tqdm
from pathlib import Path

# Add project modules to path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, "../"))

from data_processing import DataProcessing
from pocket_tts import TTSModel

# Number of documents to process before flushing to disk
BATCH_SIZE = 50


def load_data(text_dataset_path, checkpoint_path):
    """Load dataset and filter out already processed rows."""
    print("\n" + "=" * 40)
    print("STEP: LOAD DATASET")
    print("=" * 40)

    df = DataProcessing.load_from_file(text_dataset_path)
    df = df.reset_index().rename(columns={"index": "original_index"})
    # df = df.loc[:10, :]  # Limit to first 8 rows for testing

    if os.path.exists(checkpoint_path):
        print(f"Found existing checkpoint: {checkpoint_path}")
        processed_df = pd.read_csv(checkpoint_path, usecols=["original_index"])
        processed_indices = set(processed_df["original_index"].unique())
        
        remaining_df = df[~df["original_index"].isin(processed_indices)].copy()
        print(f"Resuming: {len(processed_indices)} done, {len(remaining_df)} left.")
        return remaining_df, True
    
    print(f"No checkpoint found. Starting fresh with {len(df)} documents.")
    return df, False


def save_batch(batch_results, checkpoint_path, is_resume):
    """Append a batch of results to the checkpoint CSV."""
    batch_df = pd.DataFrame(batch_results)
    
    # Save using append mode if resume; otherwise write header
    mode = 'a' if os.path.exists(checkpoint_path) else 'w'
    header = not os.path.exists(checkpoint_path)
    
    batch_df.to_csv(checkpoint_path, mode=mode, header=header, index=False)
    print(f"Saved batch of {len(batch_results)} to {checkpoint_path}")


def convert_data(df, text_document_col_name, checkpoint_path, is_resume):
    """Convert text to speech in batches with checkpointing."""
    print("\n" + "=" * 40)
    print("STEP: GENERATE AUDIO")
    print("=" * 40)

    # Initialize model and voice
    tts_model = TTSModel.load_model()
    voice_state = tts_model.get_state_for_audio_prompt("alba")

    batch_buffer = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Converting"):
        text = str(row[text_document_col_name]).strip()
        
        # 1. Generate audio
        try:
            # generate_audio returns a 1D torch tensor
            audio_tensor = tts_model.generate_audio(voice_state, text)
            
            # 2. Store metadata + audio data 
            # Note: Storing raw audio arrays in CSV will make it massive.
            # Recommendation: Save as .wav files and store path instead.
            result = row.to_dict()
            result["Speech"] = audio_tensor.tolist() # Convert tensor to list for CSV
            batch_buffer.append(result)
            
        except Exception as e:
            print(f"\nError at original_index {row['original_index']}: {e}")
            continue

        # 3. Batch flush to disk
        if len(batch_buffer) >= BATCH_SIZE:
            save_batch(batch_buffer, checkpoint_path, is_resume)
            batch_buffer = []

    # Final flush
    if batch_buffer:
        save_batch(batch_buffer, checkpoint_path, is_resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert TOLSA text to speech in batches.")

    parser.add_argument("--text_dataset_path", type=str, required=True)
    parser.add_argument("--text_document_col_name", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)

    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    
    checkpoint_csv = os.path.join(args.save_path, "tolsa_text_and_speech_checkpoint.csv")

    # 1. Load and resume
    df_to_process, is_resume = load_data(args.text_dataset_path, checkpoint_csv)
    
    if df_to_process.empty:
        print("\nAll documents processed!")
    else:
        # 2. Process
        convert_data(df_to_process, args.text_document_col_name, checkpoint_csv, is_resume)

    print("\n" + "=" * 40)
    print("PIPELINE COMPLETE")
    print(f"Final results: {checkpoint_csv}")
    print("=" * 40)