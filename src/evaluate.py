import pickle
import pandas as pd
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import PROCESSED_DATA_PATH, MODEL_PATH, VECTORIZER_PATH, METRICS_PATH, TEST_SIZE, RANDOM_STATE

# ==========================================
# EVALUATION PIPELINE
# ==========================================
def evaluate_model():
    print("--------------------------------------------------")
    print(" PHASE 4: MODEL EVALUATION")
    print("--------------------------------------------------")
    
    df = pd.read_pickle(PROCESSED_DATA_PATH)
    
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
        
    X = vectorizer.transform(df['cleaned_text'])
    y = df['target']
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
        
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"Final Accuracy: {acc:.4f}")
    
    with open(METRICS_PATH, 'w') as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(conf_matrix))
        
    print(f"Metrics saved to: {METRICS_PATH}")
    return acc

if __name__ == "__main__":
    evaluate_model()