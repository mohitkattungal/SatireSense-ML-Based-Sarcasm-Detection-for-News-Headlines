"""Test script to verify the model works with Indian headlines."""

from src.predict import SarcasmPredictor

def test_headlines():
    predictor = SarcasmPredictor()
    
    # Test headlines - mix of Indian satirical and real
    test_cases = [
        ("PM Modi Declares Every Day As Monday To Boost Productivity", "satirical"),
        ("India GDP Growth Exceeds Expectations In Third Quarter", "real"),
        ("Mumbai Local Trains To Start Valet Parking Service", "satirical"),
        ("Supreme Court Hearing On Electoral Bond Case Continues", "real"),
        ("WhatsApp University Receives UGC Recognition For Spreading Knowledge", "satirical"),
        ("Reserve Bank Keeps Interest Rates Unchanged In Latest Policy", "real"),
        ("Bengaluru Traffic Police Install Beds At Signals For Long Waits", "satirical"),
        ("Indian Athletes Win Multiple Medals At International Championship", "real"),
    ]
    
    print("\n" + "="*70)
    print("TESTING MODEL WITH INDIAN HEADLINES")
    print("="*70 + "\n")
    
    correct = 0
    for headline, expected in test_cases:
        prediction, confidence = predictor.predict(headline)
        predicted_label = "satirical" if prediction == 1 else "real"
        is_correct = predicted_label == expected
        
        if is_correct:
            correct += 1
            status = "✓"
        else:
            status = "✗"
        
        print(f"{status} {headline}")
        print(f"   Expected: {expected.upper()}")
        print(f"   Predicted: {predicted_label.upper()} (Confidence: {confidence:.1f}%)")
        print("-" * 70)
    
    accuracy = (correct / len(test_cases)) * 100
    print(f"\nAccuracy on Indian headlines: {correct}/{len(test_cases)} ({accuracy:.1f}%)")
    print("="*70 + "\n")

if __name__ == "__main__":
    test_headlines()
