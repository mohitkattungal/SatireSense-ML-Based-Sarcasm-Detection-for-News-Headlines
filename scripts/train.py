"""
Main training script for the sarcasm detection model.
Run this script to train and evaluate the model.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    DATASET_PATH, MODEL_PATH, VECTORIZER_PATH,
    CLASSIFIER_TYPE, MAX_FEATURES
)
from src.preprocessing import (
    load_dataset, preprocess_dataframe,
    print_data_statistics, print_sample_headlines
)
from src.model import (
    create_vectorizer, train_model, save_model, split_data,
    get_feature_importance
)
from src.evaluation import (
    evaluate_model, print_evaluation_results,
    print_confusion_matrix, print_classification_report,
    analyze_predictions
)


def main():
    """Main training pipeline."""
    
    print("\n" + "=" * 60)
    print("SATIRESENSE: SARCASM DETECTION FOR NEWS HEADLINES")
    print("=" * 60 + "\n")
    
    # Check if dataset exists
    if not DATASET_PATH.exists():
        print("❌ ERROR: Dataset not found!")
        print(f"Expected location: {DATASET_PATH}")
        print("\nPlease download the dataset first:")
        print("  python scripts/download_data.py")
        print("\nOr manually download from:")
        print("  https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection")
        return
    
    # Step 1: Load data
    print("STEP 1: Loading dataset...")
    print("-" * 60)
    df = load_dataset(DATASET_PATH)
    print(f"✓ Loaded {len(df):,} headlines")
    
    # Print statistics
    print_data_statistics(df)
    print_sample_headlines(df, n=3)
    
    # Step 2: Preprocess data
    print("\nSTEP 2: Preprocessing data...")
    print("-" * 60)
    df_clean = preprocess_dataframe(df)
    print(f"✓ Preprocessed {len(df_clean):,} headlines")
    
    # Step 3: Feature extraction
    print("\nSTEP 3: Extracting features with TF-IDF...")
    print("-" * 60)
    vectorizer = create_vectorizer(max_features=MAX_FEATURES)
    X = vectorizer.fit_transform(df_clean['headline_clean'])
    y = df_clean['is_sarcastic'].values
    print(f"✓ Created feature matrix: {X.shape}")
    print(f"  Vocabulary size: {len(vectorizer.get_feature_names_out()):,} terms")
    
    # Step 4: Split data
    print("\nSTEP 4: Splitting data into train/test sets...")
    print("-" * 60)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"✓ Training set: {X_train.shape[0]:,} samples")
    print(f"✓ Test set: {X_test.shape[0]:,} samples")
    
    # Step 5: Train model
    print(f"\nSTEP 5: Training {CLASSIFIER_TYPE.replace('_', ' ').title()}...")
    print("-" * 60)
    model = train_model(X_train, y_train, CLASSIFIER_TYPE)
    
    # Step 6: Evaluate model
    print("\nSTEP 6: Evaluating model on test set...")
    print("-" * 60)
    metrics = evaluate_model(model, X_test, y_test)
    
    print_evaluation_results(metrics)
    print_confusion_matrix(metrics['confusion_matrix'])
    print_classification_report(y_test, metrics['y_pred'])
    
    # Step 7: Analyze predictions
    X_test_original = df_clean.iloc[y_test.index if hasattr(y_test, 'index') else range(len(y_test))]['headline'].values[-len(y_test):]
    analyze_predictions(
        X_test_original,
        y_test,
        metrics['y_pred'],
        metrics['y_pred_proba'],
        n_examples=5
    )
    
    # Step 8: Show feature importance (for Logistic Regression)
    if CLASSIFIER_TYPE == "logistic_regression":
        print("\nSTEP 7: Analyzing feature importance...")
        print("-" * 60)
        top_sarcastic, top_real = get_feature_importance(vectorizer, model, top_n=10)
        
        if top_sarcastic:
            print("\n📊 TOP FEATURES FOR SATIRE:")
            for i, (feature, score) in enumerate(top_sarcastic, 1):
                print(f"  {i:2d}. {feature:30s} (weight: {score:7.4f})")
            
            print("\n📊 TOP FEATURES FOR REAL NEWS:")
            for i, (feature, score) in enumerate(top_real, 1):
                print(f"  {i:2d}. {feature:30s} (weight: {score:7.4f})")
    
    # Step 9: Save model
    print("\nSTEP 8: Saving model...")
    print("-" * 60)
    save_model(model, vectorizer, MODEL_PATH, VECTORIZER_PATH)
    
    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Model Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Model saved to: {MODEL_PATH}")
    print("\nYou can now use the model to predict new headlines:")
    print("  python scripts/predict_headline.py")
    print("\nOr use it programmatically:")
    print("  from src.predict import SarcasmPredictor")
    print("  predictor = SarcasmPredictor()")
    print("  predictor.predict('Your headline here')")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
