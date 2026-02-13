import pickle
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_engineering import create_features
from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE

# ==========================================
# MODEL TRAINING PIPELINE
# ==========================================
def train_model():
    print("--------------------------------------------------")
    print(" PHASE 3: MODEL TRAINING")
    print("--------------------------------------------------")
    
    X, y = create_features()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"Model successfully trained and saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_model()