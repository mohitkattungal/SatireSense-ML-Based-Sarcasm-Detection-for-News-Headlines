"""
Interactive script to predict whether headlines are sarcastic or real.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predict import SarcasmPredictor, print_prediction_result
from src.config import MODEL_PATH, VECTORIZER_PATH


def main():
    """Main prediction loop."""
    
    print("\n" + "=" * 60)
    print("SATIRESENSE: SARCASM DETECTION FOR NEWS HEADLINES")
    print("=" * 60 + "\n")
    
    # Check if model exists
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        print("❌ ERROR: Trained model not found!")
        print("\nPlease train the model first:")
        print("  python scripts/train.py")
        return
    
    # Load model
    print("Loading model...")
    predictor = SarcasmPredictor(MODEL_PATH, VECTORIZER_PATH)
    
    print("\n" + "=" * 60)
    print("Enter headlines to classify (or 'quit' to exit)")
    print("=" * 60 + "\n")
    
    # Example headlines
    examples = [
        "Area Man Passionate Defender Of What He Imagines Constitution To Be",
        "New Study Shows Eating Breakfast Linked To Living Longer",
        "Nation's Dog Owners Demand To Know Who's A Good Boy",
        "Scientists Discover New Species of Butterfly in Amazon Rainforest"
    ]
    
    print("💡 Try these examples:")
    for i, example in enumerate(examples, 1):
        print(f"  {i}. {example}")
    print()
    
    # Interactive loop
    while True:
        try:
            # Get user input
            headline = input("Enter headline (or 'quit' to exit): ").strip()
            
            if not headline:
                print("⚠️  Please enter a headline.\n")
                continue
            
            if headline.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            # Make prediction
            prediction, confidence = predictor.predict(headline)
            print_prediction_result(headline, prediction, confidence)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def predict_file(file_path: str):
    """
    Predict headlines from a text file (one headline per line).
    
    Args:
        file_path: Path to text file with headlines
    """
    predictor = SarcasmPredictor(MODEL_PATH, VECTORIZER_PATH)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        headlines = [line.strip() for line in f if line.strip()]
    
    print(f"\nPredicting {len(headlines)} headlines from {file_path}...\n")
    
    results = predictor.predict_batch(headlines)
    
    for headline, (prediction, confidence) in zip(headlines, results):
        label = "SATIRE" if prediction == 1 else "REAL"
        print(f"{label:8s} ({confidence:.2%}) | {headline}")


if __name__ == "__main__":
    # Check if file path provided as argument
    if len(sys.argv) > 1:
        predict_file(sys.argv[1])
    else:
        main()
