import pandas as pd
import pickle
import os
import sys
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import PROCESSED_DATA_PATH, VECTORIZER_PATH, MAX_FEATURES

# ==========================================
# FEATURE EXTRACTION PIPELINE
# ==========================================
def create_features():
    print("--------------------------------------------------")
    print(" PHASE 2: FEATURE ENGINEERING (TF-IDF)")
    print("--------------------------------------------------")
    
    if not os.path.exists(PROCESSED_DATA_PATH):
        raise FileNotFoundError("Processed data missing. Run preprocessing first.")
        
    df = pd.read_pickle(PROCESSED_DATA_PATH)
    
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words='english')
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['target']
    
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    return X, y

if __name__ == "__main__":
    create_features()