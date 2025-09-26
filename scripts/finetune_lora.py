#!/usr/bin/env python3
"""
LoRA fine-tuning for MarianMT (English→Turkish) using PEFT.

Defaults to:
- Base model: Helsinki-NLP/opus-tatoeba-en-tr (MarianMT)
- Data: data/train_en_tr_small.csv, data/val_en_tr_small.csv (columns: en,tr)
- Saves LoRA adapter under models/lora-en-tr

Example (PowerShell):
  $env:HF_TOKEN="<your_token>"; python scripts/finetune_lora.py --max_steps 200
"""

import os
import argparse
from dataclasses import dataclass
from typing import Dict, List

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


@dataclass
class TranslationExample:
    source_text: str
    target_text: str


class TranslationCsvDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer: AutoTokenizer, max_source_len: int = 128, max_target_len: int = 128):
        self.df = pd.read_csv(csv_path)
        if not {"en", "tr"}.issubset(self.df.columns):
            raise ValueError(f"Dataset at {csv_path} must have 'en' and 'tr' columns")
        self.examples: List[TranslationExample] = [
            TranslationExample(str(row["en"]), str(row["tr"])) for _, row in self.df.iterrows()
        ]
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        model_inputs = self.tokenizer(
            ex.source_text,
            max_length=self.max_source_len,
            padding=False,
            truncation=True,
            return_tensors="pt",
        )
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                ex.target_text,
                max_length=self.max_target_len,
                padding=False,
                truncation=True,
                return_tensors="pt",
            )
        item = {k: v.squeeze(0) for k, v in model_inputs.items()}
        item["labels"] = labels["input_ids"].squeeze(0)
        return item


def build_lora_model(model: AutoModelForSeq2SeqLM, r: int = 8, alpha: int = 16, dropout: float = 0.1) -> PeftModel:
    # Target common projection layers in Marian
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
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for MarianMT (en→tr)")
    parser.add_argument("--model_name", type=str, default="Helsinki-NLP/opus-tatoeba-en-tr")
    parser.add_argument("--train_file", type=str, default="data/train_en_tr_small.csv")
    parser.add_argument("--val_file", type=str, default="data/val_en_tr_small.csv")
    parser.add_argument("--output_dir", type=str, default="models/lora-en-tr")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Overrides epochs if > 0")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    hf_token = os.getenv("HF_TOKEN", None)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, token=hf_token)

    model = build_lora_model(base_model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    model.to(device)

    train_ds = TranslationCsvDataset(args.train_file, tokenizer)
    eval_ds = TranslationCsvDataset(args.val_file, tokenizer)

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
        eval_dataset=eval_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    trainer.save_model()  # Saves adapter weights + config

    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)

    # Save final adapter-only weights neatly
    print(f"LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()


