#!/usr/bin/env python3
"""
Evaluate style control capabilities of the fine-tuned model.
"""

import os
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
import json
from sacrebleu import BLEU, CHRF


def load_style_model(base_model_name: str, adapter_path: str, hf_token: str = None):
    """Load the base model with style adapter."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, token=hf_token)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    return model, tokenizer


def test_style_control(model, tokenizer, test_sentences: list, device: str = "cpu"):
    """Test style control with different tags."""
    model.to(device)
    model.eval()
    
    results = []
    
    for sentence in test_sentences:
        for style_tag in ["<formal>", "<casual>", "<neutral>"]:
            input_text = f"{style_tag} {sentence}"
            
            inputs = tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=128,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False
                )
            
            translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            results.append({
                "original": sentence,
                "style_tag": style_tag,
                "input": input_text,
                "translation": translation
            })
    
    return results


def evaluate_style_consistency(results: list):
    """Evaluate how well the model maintains style consistency."""
    style_groups = {}
    
    for result in results:
        original = result["original"]
        if original not in style_groups:
            style_groups[original] = []
        style_groups[original].append(result)
    
    print("Style Control Test Results:")
    print("=" * 80)
    
    for original, translations in style_groups.items():
        print(f"\nOriginal: {original}")
        print("-" * 60)
        
        for trans in translations:
            print(f"{trans['style_tag']:>10}: {trans['translation']}")
    
    return style_groups


def test_terminology_consistency(model, tokenizer, glossary_terms: dict, device: str = "cpu"):
    """Test terminology consistency using the glossary."""
    model.to(device)
    model.eval()
    
    print("\nTerminology Consistency Test:")
    print("=" * 80)
    
    test_sentences = [
        "The company provides excellent service to customers.",
        "Our business strategy focuses on market growth.",
        "The product price is competitive in the market.",
        "We need to improve our customer service quality."
    ]
    
    for sentence in test_sentences:
        print(f"\nOriginal: {sentence}")
        
        # Test with neutral style
        input_text = f"<neutral> {sentence}"
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Translation: {translation}")
        
        # Check for glossary terms
        found_terms = []
        for en_term, tr_term in glossary_terms.items():
            if en_term.lower() in sentence.lower():
                found_terms.append((en_term, tr_term))
        
        if found_terms:
            print("Glossary terms found:")
            for en, tr in found_terms:
                print(f"  {en} → {tr}")


def compare_with_baseline(model, tokenizer, test_file: str, device: str = "cpu"):
    """Compare style model with baseline on regular test set."""
    print("\nBaseline Comparison:")
    print("=" * 80)
    
    # Load test data
    df = pd.read_csv(test_file)
    test_samples = df.sample(n=min(100, len(df)), random_state=42)
    
    model.to(device)
    model.eval()
    
    predictions = []
    references = []
    
    for _, row in test_samples.iterrows():
        source = row['en']
        target = row['tr']
        
        # Use neutral style for fair comparison
        input_text = f"<neutral> {source}"
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predictions.append(translation)
        references.append([target])
    
    # Calculate BLEU and chrF scores
    bleu = BLEU()
    chrf = CHRF()
    
    bleu_score = bleu.corpus_score(predictions, references).score
    chrf_score = chrf.corpus_score(predictions, references).score
    
    print(f"Style Model Performance (neutral style):")
    print(f"BLEU Score: {bleu_score:.2f}")
    print(f"chrF Score: {chrf_score:.2f}")
    
    return bleu_score, chrf_score


def main():
    parser = argparse.ArgumentParser(description="Evaluate style control capabilities")
    parser.add_argument("--base_model", type=str, default="Helsinki-NLP/opus-tatoeba-en-tr")
    parser.add_argument("--adapter_path", type=str, default="models/lora-style")
    parser.add_argument("--test_file", type=str, default="data/val_en_tr.csv")
    parser.add_argument("--glossary_file", type=str, default="data/terminology_glossary.json")
    parser.add_argument("--output_file", type=str, default="results/style_evaluation.json")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    hf_token = os.getenv("HF_TOKEN", None)
    
    # Load model and tokenizer
    print("Loading style-aware model...")
    model, tokenizer = load_style_model(args.base_model, args.adapter_path, hf_token)
    
    # Test sentences for style control
    test_sentences = [
        "Hello, how are you today?",
        "Thank you for your help.",
        "I need to discuss this project with you.",
        "Can you please send me the report?",
        "We should meet tomorrow for the presentation."
    ]
    
    # Test style control
    print("Testing style control...")
    style_results = test_style_control(model, tokenizer, test_sentences, device)
    style_groups = evaluate_style_consistency(style_results)
    
    # Load glossary and test terminology
    with open(args.glossary_file, 'r', encoding='utf-8') as f:
        glossary = json.load(f)
    
    test_terminology_consistency(model, tokenizer, glossary, device)
    
    # Compare with baseline
    bleu_score, chrf_score = compare_with_baseline(model, tokenizer, args.test_file, device)
    
    # Save results
    results = {
        "style_control_results": style_results,
        "performance_metrics": {
            "bleu_score": bleu_score,
            "chrf_score": chrf_score
        },
        "test_sentences": test_sentences,
        "glossary_terms_tested": len(glossary)
    }
    
    os.makedirs("results", exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {args.output_file}")
    print(f"Style model BLEU: {bleu_score:.2f} (compare with baseline ~39.65)")


if __name__ == "__main__":
    main()
