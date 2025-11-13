"""
Model evaluation utilities for sarcasm detection.
"""

import numpy as np
from typing import Any, Tuple, List
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import pandas as pd


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """
    Evaluate model performance on test data.
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    return metrics


def print_evaluation_results(metrics: dict) -> None:
    """
    Print evaluation results in a formatted way.
    
    Args:
        metrics: Dictionary containing evaluation metrics
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print("=" * 60 + "\n")


def print_confusion_matrix(cm: np.ndarray) -> None:
    """
    Print confusion matrix in a readable format.
    
    Args:
        cm: Confusion matrix from sklearn
    """
    print("CONFUSION MATRIX")
    print("-" * 60)
    print(f"{'':20} | Predicted Real | Predicted Satire")
    print("-" * 60)
    print(f"{'Actual Real':20} | {cm[0][0]:14d} | {cm[0][1]:16d}")
    print(f"{'Actual Satire':20} | {cm[1][0]:14d} | {cm[1][1]:16d}")
    print("-" * 60)
    print(f"True Negatives (TN):  {cm[0][0]:,} (Correctly identified real news)")
    print(f"False Positives (FP): {cm[0][1]:,} (Real news misclassified as satire)")
    print(f"False Negatives (FN): {cm[1][0]:,} (Satire misclassified as real news)")
    print(f"True Positives (TP):  {cm[1][1]:,} (Correctly identified satire)")
    print()


def print_classification_report(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Print detailed classification report.
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
    """
    print("DETAILED CLASSIFICATION REPORT")
    print("-" * 60)
    target_names = ['Real News', 'Satire']
    print(classification_report(y_test, y_pred, target_names=target_names))


def analyze_predictions(
    X_test_original: List[str],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray = None,
    n_examples: int = 5
) -> None:
    """
    Analyze and display example predictions.
    
    Args:
        X_test_original: Original test headlines
        y_test: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities (optional)
        n_examples: Number of examples to show
    """
    print("\n" + "=" * 60)
    print("PREDICTION EXAMPLES")
    print("=" * 60)
    
    # Correctly classified examples
    correct_mask = y_test == y_pred
    correct_indices = np.where(correct_mask)[0]
    
    if len(correct_indices) > 0:
        print(f"\n✓ CORRECTLY CLASSIFIED EXAMPLES (n={min(n_examples, len(correct_indices))}):")
        print("-" * 60)
        
        for i, idx in enumerate(np.random.choice(correct_indices, min(n_examples, len(correct_indices)), replace=False), 1):
            headline = X_test_original[idx]
            true_label = "SATIRE" if y_test[idx] == 1 else "REAL"
            pred_label = "SATIRE" if y_pred[idx] == 1 else "REAL"
            
            print(f"\n{i}. {headline}")
            print(f"   True: {true_label} | Predicted: {pred_label}", end="")
            if y_pred_proba is not None:
                print(f" | Confidence: {y_pred_proba[idx]:.2%}")
            else:
                print()
    
    # Incorrectly classified examples
    incorrect_mask = y_test != y_pred
    incorrect_indices = np.where(incorrect_mask)[0]
    
    if len(incorrect_indices) > 0:
        print(f"\n\n✗ MISCLASSIFIED EXAMPLES (n={min(n_examples, len(incorrect_indices))}):")
        print("-" * 60)
        
        for i, idx in enumerate(np.random.choice(incorrect_indices, min(n_examples, len(incorrect_indices)), replace=False), 1):
            headline = X_test_original[idx]
            true_label = "SATIRE" if y_test[idx] == 1 else "REAL"
            pred_label = "SATIRE" if y_pred[idx] == 1 else "REAL"
            
            print(f"\n{i}. {headline}")
            print(f"   True: {true_label} | Predicted: {pred_label}", end="")
            if y_pred_proba is not None:
                print(f" | Confidence: {y_pred_proba[idx]:.2%}")
            else:
                print()
    
    print("\n" + "=" * 60 + "\n")


def get_misclassification_rate(y_test: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate misclassification rates for each class.
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with misclassification statistics
    """
    # Real news misclassified as satire
    real_indices = y_test == 0
    real_misclassified = np.sum((y_test[real_indices] != y_pred[real_indices]))
    real_total = np.sum(real_indices)
    
    # Satire misclassified as real
    satire_indices = y_test == 1
    satire_misclassified = np.sum((y_test[satire_indices] != y_pred[satire_indices]))
    satire_total = np.sum(satire_indices)
    
    return {
        'real_misclassified': real_misclassified,
        'real_total': real_total,
        'real_misclassification_rate': real_misclassified / real_total if real_total > 0 else 0,
        'satire_misclassified': satire_misclassified,
        'satire_total': satire_total,
        'satire_misclassification_rate': satire_misclassified / satire_total if satire_total > 0 else 0
    }
