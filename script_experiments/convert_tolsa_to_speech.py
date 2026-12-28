import os
import sys
import argparse

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

import scipy.io.wavfile

from pocket_tts import TTSModel
from tqdm.auto import tqdm

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../'))

from data_processing import DataProcessing

def load_data(text_dataset_path):
    df = DataProcessing.load_from_file(text_dataset_path)

    # df = df.loc[:6, :]

    print("\n=== First 3 Rows of Dataset ===")
    print(df.head(3))

    print("\n=== Last 3 Rows of Dataset ===")
    print(df.tail(3))

    return df

def convert_data(df, text_document_col_name):
    tts_model = TTSModel.load_model()
    voice_state = tts_model.get_state_for_audio_prompt("alba")

    text_documents = df[text_document_col_name].to_list()

    audios = []

    for text_document in tqdm(text_documents, desc="Generating audio"):
        audio = tts_model.generate_audio(voice_state, text_document)
        audios.append(audio)

    df["Speech"] = audios

    return df


def save_df(df, save_path):
    DataProcessing.save_to_file(
        df,
        save_path,
        prefix="tolsa_text_and_speech",
        save_file_type="csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert TOLSA text to speech.")

    parser.add_argument("--text_dataset_path", type=str, required=True)
    parser.add_argument("--text_document_col_name", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)

    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)

    df = load_data(args.text_dataset_path)
    df = convert_data(df, args.text_document_col_name)
    save_df(df, args.save_path)

    print("\n======================================")
    print("TOLSA TEXT-TO-SPEECH CONVERSION COMPLETE")
    print(f"Total documents processed: {len(df)}")
    print(f"Results saved to: {args.save_path}")
    print("======================================")