#!/usr/bin/env python3
"""
Final optimization run with best hyperparameters and medium dataset.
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
    peft_model.print_trainable_parameters()
    return peft_model


def evaluate_model(model, tokenizer, eval_dataset, device="cpu"):
    """Evaluate model and return BLEU score."""
    model.to(device)
    model.eval()
    
    predictions = []
    references = []
    
    # Sample 500 examples for evaluation
    eval_samples = eval_dataset.df.sample(n=min(500, len(eval_dataset.df)), random_state=42)
    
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
    
    # Calculate BLEU and chrF scores
    bleu = BLEU()
    chrf = CHRF()
    
    bleu_score = bleu.corpus_score(predictions, references).score
    chrf_score = chrf.corpus_score(predictions, references).score
    
    return bleu_score, chrf_score


def main():
    print("Final optimization run with best hyperparameters...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    hf_token = os.getenv("HF_TOKEN", None)
    base_model_name = "Helsinki-NLP/opus-tatoeba-en-tr"
    
    # Load datasets
    print("Loading datasets...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    train_dataset = TranslationDataset("data/train_en_tr_medium.csv", tokenizer)
    eval_dataset = TranslationDataset("data/val_en_tr_small.csv", tokenizer)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Evaluation samples: {len(eval_dataset)}")
    
    # Load base model
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, token=hf_token)
    model = build_lora_model(base_model, r=16, alpha=32, dropout=0.1)
    
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    
    # Create output directory
    output_dir = "models/final-optimized"
    os.makedirs(output_dir, exist_ok=True)
    
    # Training arguments with optimized settings
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=5e-5,
        num_train_epochs=2.0,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        logging_steps=50,
        gradient_accumulation_steps=1,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        max_steps=1000,  # More steps for better convergence
        warmup_ratio=0.03,
        save_total_limit=2,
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
    print("Starting training...")
    train_result = trainer.train()
    trainer.save_model()
    
    # Final evaluation
    print("Evaluating final model...")
    bleu_score, chrf_score = evaluate_model(model, tokenizer, eval_dataset, device)
    
    print(f"\n{'='*60}")
    print("FINAL OPTIMIZATION RESULTS")
    print(f"{'='*60}")
    print(f"BLEU Score: {bleu_score:.2f}")
    print(f"chrF Score: {chrf_score:.2f}")
    print(f"Training Loss: {train_result.training_loss:.4f}")
    
    # Compare with baseline
    baseline_bleu = 39.65
    improvement = bleu_score - baseline_bleu
    print(f"\nBaseline BLEU: {baseline_bleu:.2f}")
    print(f"Improvement: +{improvement:.2f} BLEU points")
    
    if bleu_score > 50:
        print("🎉 TARGET ACHIEVED: BLEU > 50!")
    else:
        print(f"Target: BLEU > 50 (current: {bleu_score:.2f})")
        print(f"Gap to target: {50 - bleu_score:.2f} BLEU points")
    
    # Save results
    results = {
        "final_bleu_score": bleu_score,
        "final_chrf_score": chrf_score,
        "training_loss": train_result.training_loss,
        "baseline_bleu": baseline_bleu,
        "improvement": improvement,
        "target_achieved": bleu_score > 50,
        "model_path": output_dir,
        "training_samples": len(train_dataset),
        "evaluation_samples": len(eval_dataset)
    }
    
    os.makedirs("results", exist_ok=True)
    with open("results/final_optimization.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: results/final_optimization.json")
    print(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
