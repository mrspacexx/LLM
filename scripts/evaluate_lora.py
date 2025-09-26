#!/usr/bin/env python3
"""
Evaluate LoRA fine-tuned model vs baseline on validation subset.
"""

import os
import argparse
import pandas as pd
import torch
import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel
from sacrebleu import BLEU, CHRF
from tqdm import tqdm


def load_lora_model(base_model_name: str, lora_path: str, hf_token: str = None):
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, token=hf_token)
    model = PeftModel.from_pretrained(base_model, lora_path)
    return tokenizer, model


def translate_batch(model, tokenizer, texts, device, batch_size=8):
    model.eval()
    predictions = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Translating"):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=128, num_beams=4, early_stopping=True)
        batch_translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend(batch_translations)
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Evaluate LoRA vs baseline")
    parser.add_argument("--base_model", type=str, default="Helsinki-NLP/opus-tatoeba-en-tr")
    parser.add_argument("--lora_path", type=str, default="models/lora-en-tr")
    parser.add_argument("--val_file", type=str, default="data/val_en_tr_small.csv")
    parser.add_argument("--output_file", type=str, default="results/lora_evaluation.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_token = os.getenv("HF_TOKEN", None)

    # Load LoRA model
    print("Loading LoRA model...")
    tokenizer, lora_model = load_lora_model(args.base_model, args.lora_path, hf_token)
    lora_model.to(device)

    # Load validation data
    val_df = pd.read_csv(args.val_file)
    source_texts = val_df["en"].tolist()
    target_texts = val_df["tr"].tolist()

    # Translate with LoRA model
    print("Translating with LoRA model...")
    lora_predictions = translate_batch(lora_model, tokenizer, source_texts, device)

    # Compute metrics
    bleu = BLEU()
    chrf = CHRF()
    lora_bleu = bleu.corpus_score(lora_predictions, [target_texts]).score
    lora_chrf = chrf.corpus_score(lora_predictions, [target_texts]).score

    # Load baseline results for comparison
    baseline_file = "results/baseline_evaluation.json"
    if os.path.exists(baseline_file):
        with open(baseline_file, "r", encoding="utf-8") as f:
            baseline_results = json.load(f)
        baseline_bleu = baseline_results["bleu_score"]
        baseline_chrf = baseline_results["chrf_score"]
    else:
        baseline_bleu = baseline_chrf = None

    # Save results
    results = {
        "lora_bleu": lora_bleu,
        "lora_chrf": lora_chrf,
        "baseline_bleu": baseline_bleu,
        "baseline_chrf": baseline_chrf,
        "bleu_improvement": lora_bleu - baseline_bleu if baseline_bleu else None,
        "chrf_improvement": lora_chrf - baseline_chrf if baseline_chrf else None,
        "sample_predictions": list(zip(source_texts[:5], target_texts[:5], lora_predictions[:5])),
    }

    os.makedirs("results", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Print summary
    print("\n" + "="*50)
    print("LoRA vs Baseline Evaluation")
    print("="*50)
    print(f"LoRA BLEU: {lora_bleu:.2f}")
    print(f"LoRA chrF: {lora_chrf:.2f}")
    if baseline_bleu:
        print(f"Baseline BLEU: {baseline_bleu:.2f}")
        print(f"Baseline chrF: {baseline_chrf:.2f}")
        print(f"BLEU Improvement: {results['bleu_improvement']:+.2f}")
        print(f"chrF Improvement: {results['chrf_improvement']:+.2f}")
    print("\nSample LoRA Translations:")
    for i, (src, ref, pred) in enumerate(results["sample_predictions"]):
        print(f"\nExample {i+1}:")
        print(f"Source: {src}")
        print(f"Reference: {ref}")
        print(f"LoRA: {pred}")


if __name__ == "__main__":
    main()
