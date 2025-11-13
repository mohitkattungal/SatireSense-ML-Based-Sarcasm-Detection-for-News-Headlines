"""
Data loading and preprocessing utilities for sarcasm detection.
"""

import json
import re
import pandas as pd
from pathlib import Path
from typing import Tuple, List
import numpy as np

def load_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load the sarcasm detection dataset from JSON file.
    
    Args:
        file_path: Path to the JSON dataset file
        
    Returns:
        DataFrame with columns: headline, is_sarcastic, (and optionally article_link)
    """
    data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    # Verify required columns exist
    if 'headline' not in df.columns or 'is_sarcastic' not in df.columns:
        raise ValueError("Dataset must contain 'headline' and 'is_sarcastic' columns")
    
    # Check for missing values
    if df['headline'].isnull().any():
        print(f"Warning: Found {df['headline'].isnull().sum()} missing headlines. Removing them.")
        df = df.dropna(subset=['headline'])
    
    return df


def clean_text(text: str) -> str:
    """
    Clean and normalize text data.
    
    Args:
        text: Input text string
        
    Returns:
        Cleaned text string
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the entire dataframe.
    
    Args:
        df: Input DataFrame with 'headline' column
        
    Returns:
        DataFrame with cleaned headlines
    """
    df = df.copy()
    
    # Clean all headlines
    df['headline_clean'] = df['headline'].apply(clean_text)
    
    # Remove any empty headlines after cleaning
    df = df[df['headline_clean'].str.len() > 0]
    
    return df


def get_data_statistics(df: pd.DataFrame) -> dict:
    """
    Calculate dataset statistics.
    
    Args:
        df: DataFrame with sarcasm data
        
    Returns:
        Dictionary containing dataset statistics
    """
    stats = {
        'total_samples': len(df),
        'sarcastic_count': df['is_sarcastic'].sum(),
        'non_sarcastic_count': (df['is_sarcastic'] == 0).sum(),
        'sarcastic_percentage': (df['is_sarcastic'].sum() / len(df)) * 100,
        'avg_headline_length': df['headline'].str.len().mean(),
        'avg_word_count': df['headline'].str.split().str.len().mean()
    }
    
    return stats


def print_data_statistics(df: pd.DataFrame) -> None:
    """
    Print dataset statistics in a formatted way.
    
    Args:
        df: DataFrame with sarcasm data
    """
    stats = get_data_statistics(df)
    
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total Samples: {stats['total_samples']:,}")
    print(f"Sarcastic Headlines: {stats['sarcastic_count']:,} ({stats['sarcastic_percentage']:.2f}%)")
    print(f"Non-Sarcastic Headlines: {stats['non_sarcastic_count']:,} ({100-stats['sarcastic_percentage']:.2f}%)")
    print(f"Average Headline Length: {stats['avg_headline_length']:.1f} characters")
    print(f"Average Word Count: {stats['avg_word_count']:.1f} words")
    print("=" * 60 + "\n")


def print_sample_headlines(df: pd.DataFrame, n: int = 5) -> None:
    """
    Print sample headlines from each class.
    
    Args:
        df: DataFrame with sarcasm data
        n: Number of samples to print per class
    """
    print("\n" + "=" * 60)
    print("SAMPLE HEADLINES")
    print("=" * 60)
    
    print(f"\n📰 SARCASTIC HEADLINES (n={n}):")
    print("-" * 60)
    sarcastic = df[df['is_sarcastic'] == 1].sample(n=min(n, len(df[df['is_sarcastic'] == 1])))
    for idx, row in enumerate(sarcastic['headline'], 1):
        print(f"{idx}. {row}")
    
    print(f"\n📄 NON-SARCASTIC HEADLINES (n={n}):")
    print("-" * 60)
    non_sarcastic = df[df['is_sarcastic'] == 0].sample(n=min(n, len(df[df['is_sarcastic'] == 0])))
    for idx, row in enumerate(non_sarcastic['headline'], 1):
        print(f"{idx}. {row}")
    
    print("=" * 60 + "\n")
