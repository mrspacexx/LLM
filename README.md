# Foreo LLM Internship Project

## Project Overview
Fine-tuning a small open-source language model (LLM/SLM) to improve translation accuracy and style, focusing on local training with Hugging Face models.

## Roadmap

### Sprint 0 – Setup & Baseline ✅
- [x] Set up environment (Python, PyTorch, Hugging Face, PEFT)
- [x] Process custom dataset (425k English–Turkish pairs)
- [x] Run baseline evaluation using MarianMT model
- [x] Measure BLEU/chrF scores (Baseline: 39.65 BLEU)

### Sprint 1 – Fine-tuning v1 ✅
- [x] Use LoRA to fine-tune MarianMT on dataset subset
- [x] Evaluate improvements vs baseline (Best: 47.54 BLEU, +7.89 improvement)

### Sprint 2 – Style adaptation ✅
- [x] Add control tags (<formal>, <casual>, <neutral>) for tone steering
- [x] Integrate glossary for terminology consistency (168 business terms)

### Sprint 3 – Optimization & Reporting ✅
- [x] Hyperparameter tuning (learning rate, epochs, LoRA parameters)
- [x] Create results tables and example translations
- [x] Document risks and mitigation strategies

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure
```
ForeoLLM/
├── data/                   # Dataset storage and terminology glossary
├── models/                 # Trained LoRA adapters and checkpoints
├── scripts/                # Training and evaluation scripts
├── results/                # Evaluation results and metrics
└── docs/                   # Comprehensive project documentation
```

## Results
- **Best BLEU Score**: 47.54 (vs baseline 39.65)
- **Improvement**: +7.89 BLEU points
- **Style Control**: Formal/casual/neutral tone steering
- **Terminology**: 168 business terms for consistency

## Usage
See individual scripts in the `scripts/` directory for specific tasks. For detailed results and analysis, see `docs/FINAL_REPORT.md`.
