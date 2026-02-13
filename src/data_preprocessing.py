import pandas as pd
import re
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH

# ==========================================
# TEXT CLEANING FUNCTION
# ==========================================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==========================================
# MAIN PREPROCESSING PIPELINE
# ==========================================
def load_and_preprocess():
    print("--------------------------------------------------")
    print(" PHASE 1: DATA INGESTION AND CLEANING")
    print("--------------------------------------------------")

    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"Error: Source file not found at {RAW_DATA_PATH}")

    try:
        df = pd.read_csv(RAW_DATA_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(RAW_DATA_PATH, encoding='latin1')

    if 'category' in df.columns:
        df = df.rename(columns={'category': 'target'})

    if 'text' not in df.columns or 'target' not in df.columns:
        raise ValueError("Dataset missing required 'text' or 'target' columns")

    df['cleaned_text'] = df['text'].apply(clean_text)
    df = df[df['cleaned_text'].str.len() > 0].reset_index(drop=True)

    df.to_pickle(PROCESSED_DATA_PATH)
    print(f"Data successfully processed and saved to: {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    load_and_preprocess()