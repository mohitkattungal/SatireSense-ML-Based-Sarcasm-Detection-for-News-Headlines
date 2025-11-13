"""
Script to merge US and Indian datasets for universal sarcasm detection model.
"""

import json
from pathlib import Path
import random

def load_jsonl(file_path):
    """Load JSON lines file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def merge_datasets():
    """Merge US and Indian datasets."""
    
    print("\n" + "="*60)
    print("MERGING US AND INDIAN DATASETS")
    print("="*60 + "\n")
    
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    
    # File paths
    us_file = data_dir / "Sarcasm_Headlines_Dataset_v2.json"
    indian_file = data_dir / "Indian_Sarcasm_Headlines.json"
    output_file = data_dir / "Combined_Sarcasm_Dataset.json"
    
    # Check if US file exists (try v2 first, then v1)
    if not us_file.exists():
        us_file = data_dir / "Sarcasm_Headlines_Dataset.json"
    
    if not us_file.exists():
        print("❌ US dataset not found. Please run download_data.py first.")
        return
    
    # Load US dataset
    print(f"Loading US dataset: {us_file.name}")
    us_data = load_jsonl(us_file)
    print(f"✓ Loaded {len(us_data):,} US headlines")
    
    # Load Indian dataset if exists
    if indian_file.exists():
        print(f"Loading Indian dataset: {indian_file.name}")
        indian_data = load_jsonl(indian_file)
        print(f"✓ Loaded {len(indian_data):,} Indian headlines")
    else:
        print("⚠ Indian dataset not found. Using US dataset only.")
        print("  Run: python scripts/scrape_indian_news.py to add Indian data")
        indian_data = []
    
    # Merge datasets
    combined_data = us_data + indian_data
    
    # Shuffle to mix everything
    random.seed(42)  # For reproducibility
    random.shuffle(combined_data)
    
    # Save merged dataset
    print(f"\nSaving combined dataset to: {output_file.name}")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in combined_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Statistics
    total = len(combined_data)
    sarcastic = sum(1 for item in combined_data if item['is_sarcastic'] == 1)
    real = total - sarcastic
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total Headlines: {total:,}")
    print(f"  US Headlines: {len(us_data):,} ({len(us_data)/total*100:.1f}%)")
    print(f"  Indian Headlines: {len(indian_data):,} ({len(indian_data)/total*100:.1f}%)")
    print(f"\nClass Distribution:")
    print(f"  Sarcastic: {sarcastic:,} ({sarcastic/total*100:.1f}%)")
    print(f"  Real News: {real:,} ({real/total*100:.1f}%)")
    print("="*60)
    
    print(f"\n✅ Combined dataset created: {output_file}")
    print("\nNext steps:")
    print("  1. Update src/config.py to use the combined dataset")
    print("  2. Run: python scripts/train.py")


if __name__ == "__main__":
    merge_datasets()
