#!/usr/bin/env python3
"""
Baseline evaluation script using MarianMT model.
Measures BLEU and chrF scores on English-Turkish translation.
"""

import os
import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer
from sacrebleu import BLEU, CHRF
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm

class BaselineEvaluator:
    def __init__(self, model_name="Helsinki-NLP/opus-tatoeba-en-tr"):
        """Initialize the baseline evaluator with MarianMT model."""
        print(f"Loading model: {model_name}")
        self.model_name = model_name
        # Optional Hugging Face token (fixes 401 if required by the hub/network)
        hf_token = os.getenv("HF_TOKEN", None)
        self.tokenizer = MarianTokenizer.from_pretrained(model_name, token=hf_token)
        self.model = MarianMTModel.from_pretrained(model_name, token=hf_token)
        
        # Move to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Using device: {self.device}")
        
        # Initialize metrics
        self.bleu = BLEU()
        self.chrf = CHRF()
    
    def translate_batch(self, texts, batch_size=8):
        """Translate a batch of texts."""
        translations = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Translating"):
            batch = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate translations
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_length=512, num_beams=4, early_stopping=True)
            
            # Decode
            batch_translations = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            translations.extend(batch_translations)
        
        return translations
    
    def evaluate_dataset(self, dataset_path, sample_size=1000):
        """Evaluate the model on a dataset."""
        print(f"Loading dataset from {dataset_path}")
        df = pd.read_csv(dataset_path)
        
        # Sample data if dataset is too large
        if len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42)
            print(f"Sampled {sample_size} examples for evaluation")
        
        # Get source and target texts (custom format: direct columns)
        source_texts = df['en'].tolist()
        target_texts = df['tr'].tolist()
        
        print(f"Evaluating on {len(source_texts)} examples...")
        
        # Translate
        predictions = self.translate_batch(source_texts)
        
        # Calculate metrics
        bleu_score = self.bleu.corpus_score(predictions, [target_texts]).score
        chrf_score = self.chrf.corpus_score(predictions, [target_texts]).score
        
        # Calculate per-sample metrics for analysis
        per_sample_bleu = []
        per_sample_chrf = []
        
        for pred, ref in zip(predictions, target_texts):
            sample_bleu = self.bleu.sentence_score(pred, [ref]).score
            sample_chrf = self.chrf.sentence_score(pred, [ref]).score
            per_sample_bleu.append(sample_bleu)
            per_sample_chrf.append(sample_chrf)
        
        results = {
            'model_name': self.model_name,
            'dataset_size': len(source_texts),
            'bleu_score': bleu_score,
            'chrf_score': chrf_score,
            'bleu_std': np.std(per_sample_bleu),
            'chrf_std': np.std(per_sample_chrf),
            'sample_predictions': list(zip(source_texts[:5], target_texts[:5], predictions[:5]))
        }
        
        return results
    
    def save_results(self, results, output_path):
        """Save evaluation results to JSON file."""
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        output_file = results_dir / output_path
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {output_file}")
        
        # Also save a human-readable summary
        summary_file = results_dir / f"summary_{output_path}"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Baseline Evaluation Results\n")
            f.write(f"==========================\n\n")
            f.write(f"Model: {results['model_name']}\n")
            f.write(f"Dataset Size: {results['dataset_size']}\n")
            f.write(f"BLEU Score: {results['bleu_score']:.2f} ± {results['bleu_std']:.2f}\n")
            f.write(f"chrF Score: {results['chrf_score']:.2f} ± {results['chrf_std']:.2f}\n\n")
            f.write("Sample Translations:\n")
            f.write("===================\n")
            for i, (src, ref, pred) in enumerate(results['sample_predictions']):
                f.write(f"\nExample {i+1}:\n")
                f.write(f"Source: {src}\n")
                f.write(f"Reference: {ref}\n")
                f.write(f"Prediction: {pred}\n")

def main():
    """Main evaluation function."""
    print("Starting baseline evaluation...")
    
    # Check if dataset exists
    dataset_path = Path("data/custom_en_tr.csv")
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        print("Please run process_custom_dataset.py first")
        return
    
    # Initialize evaluator
    evaluator = BaselineEvaluator()
    
    # Run evaluation
    results = evaluator.evaluate_dataset(dataset_path, sample_size=500)  # Smaller sample for initial testing
    
    # Save results
    evaluator.save_results(results, "baseline_evaluation.json")
    
    # Print summary
    print("\n" + "="*50)
    print("BASELINE EVALUATION RESULTS")
    print("="*50)
    print(f"Model: {results['model_name']}")
    print(f"Dataset Size: {results['dataset_size']}")
    print(f"BLEU Score: {results['bleu_score']:.2f} ± {results['bleu_std']:.2f}")
    print(f"chrF Score: {results['chrf_score']:.2f} ± {results['chrf_std']:.2f}")
    print("\nSample Translations:")
    for i, (src, ref, pred) in enumerate(results['sample_predictions']):
        print(f"\nExample {i+1}:")
        print(f"Source: {src}")
        print(f"Reference: {ref}")
        print(f"Prediction: {pred}")

if __name__ == "__main__":
    main()
