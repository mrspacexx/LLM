#!/usr/bin/env python3
"""
Prepare small train/val subsets for quick LoRA fine-tuning.
"""

import pandas as pd
from pathlib import Path

def prepare_small_subsets():
    """Create small train/val subsets for quick experimentation."""
    print("Preparing small subsets for LoRA fine-tuning...")
    
    # Read the full datasets
    train_df = pd.read_csv("data/train_en_tr.csv")
    val_df = pd.read_csv("data/val_en_tr.csv")
    
    print(f"Full train set: {len(train_df)} samples")
    print(f"Full val set: {len(val_df)} samples")
    
    # Create small subsets
    small_train = train_df.sample(n=5000, random_state=42)
    small_val = val_df.sample(n=1000, random_state=42)
    
    # Save small subsets
    small_train.to_csv("data/train_en_tr_small.csv", index=False)
    small_val.to_csv("data/val_en_tr_small.csv", index=False)
    
    print(f"Small train set: {len(small_train)} samples -> data/train_en_tr_small.csv")
    print(f"Small val set: {len(small_val)} samples -> data/val_en_tr_small.csv")
    
    return "data/train_en_tr_small.csv", "data/val_en_tr_small.csv"

if __name__ == "__main__":
    prepare_small_subsets()
