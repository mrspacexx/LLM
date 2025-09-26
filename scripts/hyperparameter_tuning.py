#!/usr/bin/env python3
"""
Hyperparameter tuning for LoRA fine-tuning to optimize BLEU score.
"""

import os
import argparse
import pandas as pd
import torch
import json
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from sacrebleu import BLEU, CHRF
import itertools


class TranslationDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer: AutoTokenizer, max_source_len: int = 128, max_target_len: int = 128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        source_text = row['en']
        target_text = row['tr']
        
        model_inputs = self.tokenizer(
            source_text,
            max_length=self.max_source_len,
            padding=False,
            truncation=True,
            return_tensors="pt",
        )
        
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                target_text,
                max_length=self.max_target_len,
                padding=False,
                truncation=True,
                return_tensors="pt",
            )
        
        item = {k: v.squeeze(0) for k, v in model_inputs.items()}
        item["labels"] = labels["input_ids"].squeeze(0)
        return item


def build_lora_model(model: AutoModelForSeq2SeqLM, r: int = 16, alpha: int = 32, dropout: float = 0.1) -> PeftModel:
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    return peft_model


def evaluate_model(model, tokenizer, eval_dataset, device="cpu"):
    """Evaluate model and return BLEU score."""
    model.to(device)
    model.eval()
    
    predictions = []
    references = []
    
    # Sample 200 examples for evaluation
    eval_samples = eval_dataset.df.sample(n=min(200, len(eval_dataset.df)), random_state=42)
    
    for _, row in eval_samples.iterrows():
        source = row['en']
        target = row['tr']
        
        inputs = tokenizer(
            source,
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
    
    # Calculate BLEU score
    bleu = BLEU()
    bleu_score = bleu.corpus_score(predictions, references).score
    
    return bleu_score


def train_and_evaluate(config, train_dataset, eval_dataset, base_model_name, hf_token, device="cpu"):
    """Train model with given config and return BLEU score."""
    print(f"Training with config: {config}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, token=hf_token)
    model = build_lora_model(base_model, r=config['lora_r'], alpha=config['lora_alpha'], dropout=config['lora_dropout'])
    
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    
    # Create output directory
    output_dir = f"models/tuning_r{config['lora_r']}_a{config['lora_alpha']}_lr{config['learning_rate']}"
    os.makedirs(output_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        num_train_epochs=config['epochs'],
        eval_strategy="no",  # Skip evaluation during training for speed
        save_steps=1000,
        logging_steps=50,
        gradient_accumulation_steps=config['gradient_accumulation'],
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        max_steps=config['max_steps'],
        warmup_ratio=0.03,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Train
    trainer.train()
    trainer.save_model()
    
    # Evaluate
    bleu_score = evaluate_model(model, tokenizer, eval_dataset, device)
    
    print(f"BLEU Score: {bleu_score:.2f}")
    return bleu_score, output_dir


def hyperparameter_search():
    """Perform hyperparameter search."""
    print("Starting hyperparameter tuning...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    hf_token = os.getenv("HF_TOKEN", None)
    base_model_name = "Helsinki-NLP/opus-tatoeba-en-tr"
    
    # Load datasets
    print("Loading datasets...")
    train_df = pd.read_csv("data/train_en_tr_small.csv")
    val_df = pd.read_csv("data/val_en_tr_small.csv")
    
    # Create larger training subset for better results
    large_train_df = train_df.sample(n=min(20000, len(train_df)), random_state=42)
    large_train_df.to_csv("data/train_en_tr_tuning.csv", index=False)
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    train_dataset = TranslationDataset("data/train_en_tr_tuning.csv", tokenizer)
    eval_dataset = TranslationDataset("data/val_en_tr_small.csv", tokenizer)
    
    # Hyperparameter search space
    search_space = {
        'learning_rate': [3e-5, 5e-5, 8e-5],
        'lora_r': [8, 16, 32],
        'lora_alpha': [16, 32, 64],
        'lora_dropout': [0.05, 0.1, 0.15],
        'batch_size': [4, 8],
        'epochs': [1.0, 2.0],
        'max_steps': [300, 500],
        'gradient_accumulation': [1, 2]
    }
    
    # Generate config combinations (limit to most promising ones)
    configs = [
        # High-performing configs based on previous results
        {'learning_rate': 5e-5, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.1, 
         'batch_size': 8, 'epochs': 2.0, 'max_steps': 500, 'gradient_accumulation': 1},
        
        {'learning_rate': 8e-5, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.1, 
         'batch_size': 8, 'epochs': 2.0, 'max_steps': 500, 'gradient_accumulation': 1},
        
        {'learning_rate': 5e-5, 'lora_r': 32, 'lora_alpha': 64, 'lora_dropout': 0.1, 
         'batch_size': 8, 'epochs': 2.0, 'max_steps': 500, 'gradient_accumulation': 1},
        
        {'learning_rate': 5e-5, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05, 
         'batch_size': 8, 'epochs': 2.0, 'max_steps': 500, 'gradient_accumulation': 1},
        
        {'learning_rate': 5e-5, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.1, 
         'batch_size': 8, 'epochs': 2.0, 'max_steps': 800, 'gradient_accumulation': 1},
    ]
    
    results = []
    
    for i, config in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"Config {i+1}/{len(configs)}")
        print(f"{'='*60}")
        
        try:
            bleu_score, model_path = train_and_evaluate(
                config, train_dataset, eval_dataset, base_model_name, hf_token, device
            )
            
            result = {
                'config_id': i+1,
                'config': config,
                'bleu_score': bleu_score,
                'model_path': model_path
            }
            results.append(result)
            
            print(f"Config {i+1} completed - BLEU: {bleu_score:.2f}")
            
        except Exception as e:
            print(f"Config {i+1} failed: {e}")
            continue
    
    # Sort results by BLEU score
    results.sort(key=lambda x: x['bleu_score'], reverse=True)
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/hyperparameter_tuning.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print("HYPERPARAMETER TUNING RESULTS")
    print(f"{'='*60}")
    
    for i, result in enumerate(results[:3]):  # Top 3
        print(f"\nRank {i+1}: BLEU {result['bleu_score']:.2f}")
        print(f"Config: {result['config']}")
        print(f"Model: {result['model_path']}")
    
    best_config = results[0] if results else None
    if best_config:
        print(f"\nBest BLEU Score: {best_config['bleu_score']:.2f}")
        print(f"Best Config: {best_config['config']}")
        
        if best_config['bleu_score'] > 50:
            print("🎉 TARGET ACHIEVED: BLEU > 50!")
        else:
            print(f"Target: BLEU > 50 (current best: {best_config['bleu_score']:.2f})")
    
    return results


if __name__ == "__main__":
    hyperparameter_search()
