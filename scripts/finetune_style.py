#!/usr/bin/env python3
"""
Fine-tune model with style-tagged data for style control.
"""

import os
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel


class StyleTaggedDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer: AutoTokenizer, max_source_len: int = 128, max_target_len: int = 128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        source_text = row['en_tagged']
        target_text = row['tr_tagged']
        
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Style-aware LoRA fine-tuning")
    parser.add_argument("--base_model", type=str, default="Helsinki-NLP/opus-tatoeba-en-tr")
    parser.add_argument("--train_file", type=str, default="data/train_en_tr_tagged_small.csv")
    parser.add_argument("--val_file", type=str, default="data/val_en_tr_tagged.csv")
    parser.add_argument("--output_dir", type=str, default="models/lora-style")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    hf_token = os.getenv("HF_TOKEN", None)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model, token=hf_token)

    model = build_lora_model(base_model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    model.to(device)

    # Load style-tagged training data
    train_ds = StyleTaggedDataset(args.train_file, tokenizer)
    
    # Load regular validation data (without style tags for fair comparison)
    val_df = pd.read_csv(args.val_file)
    val_ds = StyleTaggedDataset(args.val_file, tokenizer)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    os.makedirs(args.output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        max_steps=args.max_steps if args.max_steps and args.max_steps > 0 else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    trainer.save_model()

    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)

    print(f"Style-aware LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
