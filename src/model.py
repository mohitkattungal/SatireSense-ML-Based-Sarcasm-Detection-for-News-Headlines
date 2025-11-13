"""
Model training and management for sarcasm detection.
"""

import pickle
from pathlib import Path
from typing import Tuple, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pandas as pd

from src.config import (
    TEST_SIZE, RANDOM_STATE, MAX_FEATURES, 
    REMOVE_STOPWORDS, MIN_DF, MAX_DF,
    CLASSIFIER_TYPE, LOGISTIC_REGRESSION_PARAMS, NAIVE_BAYES_PARAMS
)


def create_vectorizer(max_features: int = MAX_FEATURES) -> TfidfVectorizer:
    """
    Create a TF-IDF vectorizer for text feature extraction.
    
    Args:
        max_features: Maximum number of features to extract
        
    Returns:
        Configured TfidfVectorizer
    """
    stop_words = 'english' if REMOVE_STOPWORDS else None
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words,
        min_df=MIN_DF,
        max_df=MAX_DF,
        ngram_range=(1, 2),  # Use unigrams and bigrams
        strip_accents='unicode',
        lowercase=True
    )
    
    return vectorizer


def create_classifier(classifier_type: str = CLASSIFIER_TYPE) -> Any:
    """
    Create a classifier based on the specified type.
    
    Args:
        classifier_type: Type of classifier ('logistic_regression' or 'naive_bayes')
        
    Returns:
        Configured classifier
    """
    if classifier_type == "logistic_regression":
        return LogisticRegression(**LOGISTIC_REGRESSION_PARAMS)
    elif classifier_type == "naive_bayes":
        return MultinomialNB(**NAIVE_BAYES_PARAMS)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")


def split_data(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and testing sets.
    
    Args:
        X: Feature matrix
        y: Target labels
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classifier_type: str = CLASSIFIER_TYPE
) -> Any:
    """
    Train a classifier on the training data.
    
    Args:
        X_train: Training features
        y_train: Training labels
        classifier_type: Type of classifier to train
        
    Returns:
        Trained classifier
    """
    classifier = create_classifier(classifier_type)
    
    print(f"\nTraining {classifier_type.replace('_', ' ').title()}...")
    classifier.fit(X_train, y_train)
    print("✓ Training complete!")
    
    return classifier


def save_model(model: Any, vectorizer: TfidfVectorizer, model_path: Path, vectorizer_path: Path) -> None:
    """
    Save the trained model and vectorizer to disk.
    
    Args:
        model: Trained classifier
        vectorizer: Fitted TfidfVectorizer
        model_path: Path to save the model
        vectorizer_path: Path to save the vectorizer
    """
    # Create models directory if it doesn't exist
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save vectorizer
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"\n✓ Model saved to: {model_path}")
    print(f"✓ Vectorizer saved to: {vectorizer_path}")


def load_model(model_path: Path, vectorizer_path: Path) -> Tuple[Any, TfidfVectorizer]:
    """
    Load a trained model and vectorizer from disk.
    
    Args:
        model_path: Path to the saved model
        vectorizer_path: Path to the saved vectorizer
        
    Returns:
        Tuple of (model, vectorizer)
    """
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Load vectorizer
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    
    return model, vectorizer


def get_feature_importance(
    vectorizer: TfidfVectorizer,
    classifier: Any,
    top_n: int = 20
) -> Tuple[list, list]:
    """
    Get the most important features for each class.
    
    Args:
        vectorizer: Fitted TfidfVectorizer
        classifier: Trained classifier
        top_n: Number of top features to return
        
    Returns:
        Tuple of (top_sarcastic_features, top_real_features)
    """
    feature_names = vectorizer.get_feature_names_out()
    
    if hasattr(classifier, 'coef_'):
        # For logistic regression
        coefficients = classifier.coef_[0]
        
        # Top features for sarcastic (positive coefficients)
        top_sarcastic_idx = coefficients.argsort()[-top_n:][::-1]
        top_sarcastic = [(feature_names[i], coefficients[i]) for i in top_sarcastic_idx]
        
        # Top features for real (negative coefficients)
        top_real_idx = coefficients.argsort()[:top_n]
        top_real = [(feature_names[i], abs(coefficients[i])) for i in top_real_idx]
        
        return top_sarcastic, top_real
    else:
        # For Naive Bayes
        return [], []
