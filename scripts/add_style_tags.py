#!/usr/bin/env python3
"""
Add style control tags (<formal>, <casual>) to the dataset for tone steering.
"""

import pandas as pd
import random
from pathlib import Path

def add_style_tags():
    """Add style tags to the dataset based on content analysis."""
    print("Adding style control tags to dataset...")
    
    # Load the dataset
    df = pd.read_csv("data/train_en_tr.csv")
    print(f"Original dataset: {len(df)} samples")
    
    # Define style indicators
    formal_indicators = [
        'please', 'thank you', 'would you', 'could you', 'may i', 'sir', 'madam',
        'respectfully', 'sincerely', 'regarding', 'concerning', 'therefore', 'however',
        'furthermore', 'moreover', 'nevertheless', 'consequently', 'accordingly'
    ]
    
    casual_indicators = [
        'hey', 'hi', 'hello', 'yeah', 'yep', 'nope', 'cool', 'awesome', 'great',
        'sure', 'okay', 'ok', 'thanks', 'thx', 'gonna', 'wanna', 'gotta', 'kinda',
        'sorta', 'pretty', 'really', 'totally', 'absolutely', 'definitely', 'maybe'
    ]
    
    # Function to classify style
    def classify_style(text):
        text_lower = text.lower()
        
        formal_count = sum(1 for indicator in formal_indicators if indicator in text_lower)
        casual_count = sum(1 for indicator in casual_indicators if indicator in text_lower)
        
        # Check for punctuation patterns
        if text.endswith('!') or '?' in text:
            casual_count += 1
        if text.endswith('.') and len(text.split()) > 10:
            formal_count += 1
            
        # Check for contractions
        contractions = ["don't", "won't", "can't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "wouldn't", "couldn't", "shouldn't"]
        if any(contraction in text_lower for contraction in contractions):
            casual_count += 1
            
        # Check for sentence length (shorter = more casual)
        if len(text.split()) <= 5:
            casual_count += 1
        elif len(text.split()) >= 15:
            formal_count += 1
            
        if formal_count > casual_count:
            return 'formal'
        elif casual_count > formal_count:
            return 'casual'
        else:
            return 'neutral'
    
    # Add style tags
    df['style'] = df['en'].apply(classify_style)
    
    # Create style-tagged versions
    df_tagged = df.copy()
    df_tagged['en_tagged'] = df_tagged.apply(lambda row: f"<{row['style']}> {row['en']}", axis=1)
    df_tagged['tr_tagged'] = df_tagged.apply(lambda row: f"<{row['style']}> {row['tr']}", axis=1)
    
    # Show distribution
    style_dist = df['style'].value_counts()
    print(f"\nStyle distribution:")
    for style, count in style_dist.items():
        print(f"  {style}: {count} ({count/len(df)*100:.1f}%)")
    
    # Save tagged dataset
    output_path = Path("data/train_en_tr_tagged.csv")
    df_tagged[['en_tagged', 'tr_tagged', 'style']].to_csv(output_path, index=False)
    
    print(f"\nTagged dataset saved to: {output_path}")
    print(f"Sample tagged examples:")
    
    # Show examples
    for style in ['formal', 'casual', 'neutral']:
        examples = df_tagged[df_tagged['style'] == style].head(2)
        if not examples.empty:
            print(f"\n{style.upper()} examples:")
            for _, row in examples.iterrows():
                print(f"  EN: {row['en_tagged']}")
                print(f"  TR: {row['tr_tagged']}")
    
    return output_path

if __name__ == "__main__":
    add_style_tags()
