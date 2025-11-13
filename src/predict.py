"""
Prediction utilities for new headlines.
"""

from typing import List, Tuple, Any
import numpy as np
from pathlib import Path

from src.model import load_model
from src.preprocessing import clean_text
from src.config import MODEL_PATH, VECTORIZER_PATH


class SarcasmPredictor:
    """Class for making sarcasm predictions on new headlines."""
    
    def __init__(self, model_path: Path = MODEL_PATH, vectorizer_path: Path = VECTORIZER_PATH):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path: Path to the trained model
            vectorizer_path: Path to the fitted vectorizer
        """
        self.model, self.vectorizer = load_model(model_path, vectorizer_path)
        print("✓ Model and vectorizer loaded successfully!")
    
    def predict(self, headline: str) -> Tuple[int, float]:
        """
        Predict whether a headline is sarcastic.
        
        Args:
            headline: News headline text
            
        Returns:
            Tuple of (prediction, confidence)
            prediction: 0 for real, 1 for satire
            confidence: Probability score
        """
        # Clean the headline
        cleaned = clean_text(headline)
        
        # Vectorize
        features = self.vectorizer.transform([cleaned])
        
        # Predict
        prediction = self.model.predict(features)[0]
        
        # Get confidence if available
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            confidence = probabilities[prediction]
        else:
            confidence = 1.0  # For models without probability estimates
        
        return int(prediction), float(confidence)
    
    def predict_batch(self, headlines: List[str]) -> List[Tuple[int, float]]:
        """
        Predict for multiple headlines at once.
        
        Args:
            headlines: List of news headline texts
            
        Returns:
            List of tuples (prediction, confidence)
        """
        # Clean all headlines
        cleaned = [clean_text(h) for h in headlines]
        
        # Vectorize
        features = self.vectorizer.transform(cleaned)
        
        # Predict
        predictions = self.model.predict(features)
        
        # Get confidences
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)
            confidences = [probabilities[i][pred] for i, pred in enumerate(predictions)]
        else:
            confidences = [1.0] * len(predictions)
        
        return list(zip([int(p) for p in predictions], confidences))
    
    def explain_prediction(self, headline: str, top_n: int = 5) -> dict:
        """
        Get prediction with explanation of important features.
        
        Args:
            headline: News headline text
            top_n: Number of top features to show
            
        Returns:
            Dictionary with prediction details and feature importance
        """
        # Get prediction
        prediction, confidence = self.predict(headline)
        
        # Clean the headline
        cleaned = clean_text(headline)
        
        # Vectorize
        features = self.vectorizer.transform([cleaned])
        
        # Get feature names and values
        feature_names = self.vectorizer.get_feature_names_out()
        feature_values = features.toarray()[0]
        
        # Get non-zero features (features present in the headline)
        nonzero_indices = np.nonzero(feature_values)[0]
        present_features = [(feature_names[i], feature_values[i]) for i in nonzero_indices]
        
        # Sort by TF-IDF value
        present_features.sort(key=lambda x: x[1], reverse=True)
        top_features = present_features[:top_n]
        
        result = {
            'headline': headline,
            'prediction': 'SATIRE' if prediction == 1 else 'REAL',
            'confidence': confidence,
            'top_features': top_features
        }
        
        return result


def format_prediction(prediction: int, confidence: float) -> str:
    """
    Format prediction result as a readable string.
    
    Args:
        prediction: 0 for real, 1 for satire
        confidence: Confidence score
        
    Returns:
        Formatted prediction string
    """
    label = "🎭 SATIRE" if prediction == 1 else "📰 REAL NEWS"
    return f"{label} (Confidence: {confidence:.2%})"


def print_prediction_result(headline: str, prediction: int, confidence: float) -> None:
    """
    Print prediction result in a formatted way.
    
    Args:
        headline: The input headline
        prediction: 0 for real, 1 for satire
        confidence: Confidence score
    """
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Headline: {headline}")
    print("-" * 60)
    print(f"Prediction: {format_prediction(prediction, confidence)}")
    print("=" * 60 + "\n")
