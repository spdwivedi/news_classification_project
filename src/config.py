import os

# ==========================================
# PROJECT DIRECTORY CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# ==========================================
# FILE PATHS
# ==========================================
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'news_data.csv')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'processed_data.pkl')
MODEL_PATH = os.path.join(MODELS_DIR, 'news_classifier.pkl')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
METRICS_PATH = os.path.join(RESULTS_DIR, 'metrics.txt')

# ==========================================
# MODEL PARAMETERS
# ==========================================
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 5000