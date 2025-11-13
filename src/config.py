"""
Configuration settings for the SatireSense project.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Dataset configuration
# Priority order: Combined (US+Indian) > US v2 > US v1
DATASET_FILENAME = "Combined_Sarcasm_Dataset.json"
DATASET_PATH = RAW_DATA_DIR / DATASET_FILENAME

# Fallback to US-only datasets if combined doesn't exist
if not DATASET_PATH.exists():
    DATASET_FILENAME = "Sarcasm_Headlines_Dataset_v2.json"
    DATASET_PATH = RAW_DATA_DIR / DATASET_FILENAME
    
    if not DATASET_PATH.exists():
        DATASET_FILENAME = "Sarcasm_Headlines_Dataset.json"
        DATASET_PATH = RAW_DATA_DIR / DATASET_FILENAME

# Model configuration
MODEL_FILENAME = "sarcasm_classifier.pkl"
VECTORIZER_FILENAME = "tfidf_vectorizer.pkl"
MODEL_PATH = MODELS_DIR / MODEL_FILENAME
VECTORIZER_PATH = MODELS_DIR / VECTORIZER_FILENAME

# Training configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 5000

# Text preprocessing configuration
REMOVE_STOPWORDS = True
MIN_DF = 2  # Minimum document frequency
MAX_DF = 0.8  # Maximum document frequency (as ratio)

# Model hyperparameters
CLASSIFIER_TYPE = "logistic_regression"  # Options: "logistic_regression", "naive_bayes"
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
    "solver": "lbfgs"
}
NAIVE_BAYES_PARAMS = {
    "alpha": 1.0
}
