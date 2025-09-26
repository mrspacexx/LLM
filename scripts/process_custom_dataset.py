#!/usr/bin/env python3
"""
Process the custom TR2EN.txt dataset for training and evaluation.
"""

import pandas as pd
from pathlib import Path
import random

def process_custom_dataset():
    """Process the custom TR2EN.txt dataset."""
    print("Processing custom TR2EN.txt dataset...")
    
    # Read the tab-separated file
    df = pd.read_csv("TR2EN.txt", sep="\t", header=None, names=["en", "tr"])
    
    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Show sample data
    print("\nSample data:")
    print(df.head())
    
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Save the full dataset
    output_path = data_dir / "custom_en_tr.csv"
    df.to_csv(output_path, index=False)
    
    # Create train/validation split (90/10)
    random.seed(42)
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    split_idx = int(0.9 * len(df_shuffled))
    train_df = df_shuffled[:split_idx]
    val_df = df_shuffled[split_idx:]
    
    # Save splits
    train_path = data_dir / "train_en_tr.csv"
    val_path = data_dir / "val_en_tr.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    
    print(f"\nDataset saved to {output_path}")
    print(f"Train set: {len(train_df)} samples -> {train_path}")
    print(f"Validation set: {len(val_df)} samples -> {val_path}")
    
    return output_path, train_path, val_path

if __name__ == "__main__":
    process_custom_dataset()
