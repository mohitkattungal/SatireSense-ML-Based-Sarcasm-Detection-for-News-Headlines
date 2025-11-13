"""
Script to download the News Headlines Dataset for Sarcasm Detection.
This downloads the dataset from the GitHub mirror.
"""

import os
import json
import urllib.request
from pathlib import Path

def download_dataset():
    """Download the sarcasm detection dataset from GitHub."""
    
    # Dataset URLs (GitHub mirror)
    urls = [
        "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json",
        "https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset_v2.json"
    ]
    
    # Create data directory if it doesn't exist
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("DOWNLOADING SARCASM DETECTION DATASET")
    print("=" * 60)
    
    for idx, url in enumerate(urls, 1):
        filename = url.split('/')[-1]
        output_path = data_dir / filename
        
        print(f"\n[{idx}/{len(urls)}] Downloading: {filename}")
        print(f"Source: {url}")
        
        try:
            # Download the file
            urllib.request.urlretrieve(url, output_path)
            
            # Verify the download
            if output_path.exists():
                # Load and check the data
                with open(output_path, 'r', encoding='utf-8') as f:
                    data = [json.loads(line) for line in f]
                
                print(f"✓ Successfully downloaded: {output_path}")
                print(f"  Total records: {len(data)}")
                
                # Count sarcastic vs non-sarcastic
                sarcastic = sum(1 for item in data if item.get('is_sarcastic', 0) == 1)
                non_sarcastic = len(data) - sarcastic
                print(f"  Sarcastic headlines: {sarcastic}")
                print(f"  Non-sarcastic headlines: {non_sarcastic}")
                
        except Exception as e:
            print(f"✗ Error downloading {filename}: {e}")
    
    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE!")
    print("=" * 60)
    print(f"\nDataset saved to: {data_dir}")
    print("\nYou can now run the training script:")
    print("  python scripts/train.py")

if __name__ == "__main__":
    download_dataset()
