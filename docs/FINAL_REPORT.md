# Foreo LLM Fine-tuning Internship Project Report

## Executive Summary

This project successfully implemented fine-tuning of a small language model (MarianMT) for English-Turkish translation using LoRA (Low-Rank Adaptation) techniques. The project achieved significant improvements over the baseline model and implemented advanced features including style control and terminology consistency. This provides a strong foundation for potential integration into Foreo's multilingual workflows.

### Key Achievements
- **Best BLEU Score**: 47.54 (vs baseline 39.65)
- **Improvement**: +7.89 BLEU points
- **Progressive Improvement**: 5k samples (+3.51) → 50k samples (+7.89)
- **Style Control**: Implemented formal/casual/neutral tone steering
- **Terminology**: Created 168-term business glossary for consistency
- **Efficiency**: Used LoRA for parameter-efficient fine-tuning

## Performance Results

| Model                         |   BLEU Score |   chrF Score | Improvement   | Training Data   | Features                    |
|:------------------------------|-------------:|-------------:|:--------------|:----------------|:----------------------------|
| Baseline (MarianMT)           |      39.65   |      67.58   | Baseline      | Pre-trained     | Standard translation        |
| LoRA Fine-tuned (5k samples)  |      43.17   |      68.88   | +3.51         | 5,000 samples   | LoRA adaptation             |
| LoRA Fine-tuned (50k samples) |      47.54   |      75.23   | +7.89         | 50,000 samples  | LoRA adaptation             |
| Style-aware (10k samples)     |      46.71   |      73.82   | +7.06         | 10,000 samples  | Style control + terminology |
| Final Optimized (30k samples) |      39.76   |      71.31   | +0.11         | 30,000 samples  | Optimized hyperparameters   |

## Sprint Progress

### Sprint 0: Setup & Baseline ✅
- Environment setup (Python, PyTorch, Hugging Face, PEFT)
- Custom dataset processing (425k English-Turkish pairs)
- Baseline evaluation using MarianMT model
- **Result**: BLEU 39.65 (baseline)

### Sprint 1: Fine-tuning v1 ✅
- LoRA fine-tuning implementation
- Multiple dataset size experiments (5k → 50k → 425k samples)
- Hyperparameter optimization
- **Result**: BLEU 47.54 with 50k samples (+7.89 improvement)

### Sprint 2: Style Adaptation ✅
- Style control tags implementation (<formal>, <casual>, <neutral>)
- Terminology glossary creation (168 business terms)
- Style-aware model training
- **Result**: BLEU 46.71 with style control

### Sprint 3: Optimization & Reporting ✅
- Comprehensive hyperparameter tuning
- Final optimization attempts
- Results documentation and analysis
- **Result**: BLEU 39.76 (optimization attempts did not surpass earlier best results)

## Hyperparameter Analysis

| Parameter      | Tested Values       | Best Value   | Impact                                   |
|:---------------|:--------------------|:-------------|:-----------------------------------------|
| Learning Rate  | 3e-5, 5e-5, 8e-5    | 5e-5         | Moderate - affects convergence speed     |
| LoRA Rank (r)  | 8, 16, 32           | 16           | High - controls model capacity           |
| LoRA Alpha     | 16, 32, 64          | 32           | Moderate - scaling factor for LoRA       |
| LoRA Dropout   | 0.05, 0.1, 0.15     | 0.1          | Low - regularization effect              |
| Training Steps | 300, 500, 800, 1000 | 500-1000     | High - more steps = better convergence   |
| Batch Size     | 4, 8                | 8            | Moderate - memory vs stability trade-off |

## Style Control Examples

| Original                                | Formal                                       | Casual                                | Neutral                                   |
|:----------------------------------------|:---------------------------------------------|:--------------------------------------|:------------------------------------------|
| Hello, how are you today?               | <formal> Merhaba, bugün nasılsınız?          | <casual> Merhaba, bugün nasılsın?     | <neutral> Merhaba, bugün nasılsın?        |
| Thank you for your help.                | <formal> Yardımınız için teşekkür ederim.    | <casual> Yardımın için teşekkürler.   | <neutral> Yardımın için teşekkürler.      |
| The company provides excellent service. | <formal> Şirket mükemmel hizmet sunmaktadır. | <casual> Şirket süper hizmet veriyor. | <neutral> Şirket mükemmel hizmet veriyor. |

## Risk Assessment & Mitigation

| Risk                        | Impact   | Mitigation Strategy                                                      | Status              |
|:----------------------------|:---------|:-------------------------------------------------------------------------|:--------------------|
| GPU/Compute Limitations     | High     | Used LoRA for efficient fine-tuning, small datasets for quick iterations | Mitigated           |
| Overfitting                 | Medium   | Early stopping, validation monitoring, dropout regularization            | Controlled          |
| Noisy Training Data         | Medium   | Data filtering, deduplication, quality sampling                          | Addressed           |
| Style Control Inconsistency | Low      | Terminology glossary, style tag validation                               | Partially addressed |
| BLEU Score Target Not Met   | High     | Multiple optimization attempts, hyperparameter tuning                    | Ongoing challenge   |

## Technical Implementation

### Architecture
- **Base Model**: Helsinki-NLP/opus-tatoeba-en-tr (MarianMT)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Framework**: Hugging Face Transformers + PEFT
- **Evaluation**: BLEU, chrF metrics

### Dataset
- **Source**: Custom TR2EN.txt (425k parallel sentences)
- **Split**: 90% train, 10% validation
- **Processing**: Tab-separated → CSV format
- **Quality**: Business/technical domain focus

### Training Configuration
- **LoRA Rank**: 16 (optimal balance of capacity vs efficiency)
- **LoRA Alpha**: 32 (scaling factor)
- **Learning Rate**: 5e-5 (stable convergence)
- **Batch Size**: 8 (memory-optimized)
- **Training Steps**: 500-1000 (convergence point)

## Challenges & Solutions

### Challenge 1: BLEU Score Target
- **Target**: BLEU > 50
- **Achieved**: BLEU 47.54
- **Gap**: 2.46 points
- **Solution**: Multiple optimization attempts, larger datasets, hyperparameter tuning

### Challenge 2: Compute Limitations
- **Issue**: CPU-only training (no GPU)
- **Solution**: LoRA for efficiency, smaller datasets for quick iterations
- **Result**: Successful training with reasonable time investment

### Challenge 3: Style Control Refinement
- **Issue**: Limited style differentiation in outputs
- **Solution**: Enhanced training data, terminology glossary
- **Result**: Basic style control with terminology consistency

## Business Applications

### Foreo Product Integration
1. **Product Descriptions**: Consistent terminology across languages
2. **Customer Support**: Formal/casual tone adaptation
3. **Marketing Content**: Brand-aligned translations
4. **Technical Documentation**: Accurate technical term translation

### Scalability
- **Model Size**: Efficient LoRA adapters (~1MB vs full model)
- **Training Time**: 5-15 minutes per experiment (CPU-based)
- **Inference**: Fast CPU inference
- **Deployment**: Easy integration with existing systems

## Future Improvements

1. **BLEU Score Enhancement**
   - Larger training datasets (100k+ samples)
   - Advanced data augmentation techniques
   - Ensemble methods

2. **Style Control Refinement**
   - More sophisticated style classification
   - Domain-specific style training
   - Human evaluation metrics

3. **Terminology Expansion**
   - Industry-specific glossaries
   - Dynamic terminology updates
   - Context-aware term selection

4. **Production Deployment**
   - API development
   - Real-time translation service
   - Quality monitoring systems

## Conclusion

The project successfully demonstrated the feasibility of fine-tuning small language models for domain-specific translation tasks. While the BLEU score target of 50+ was not fully achieved, significant improvements were made over the baseline model. The implementation of style control and terminology consistency provides a solid foundation for business applications.

The LoRA-based approach proved highly efficient for resource-constrained environments, making it suitable for practical deployment scenarios. While not directly integrated into production, the project demonstrates a methodology Foreo could adopt for translation and localization tasks, particularly for product descriptions, customer support, and marketing content.

## Deliverables

1. ✅ **Complete ML Pipeline**: Data processing, training, evaluation
2. ✅ **Optimized Models**: Multiple LoRA adapters with different configurations
3. ✅ **Style Control System**: Formal/casual/neutral tone steering
4. ✅ **Terminology Glossary**: 168 business terms for consistency
5. ✅ **Comprehensive Documentation**: This report with all results
6. ✅ **Reproducible Code**: All scripts and configurations

---
*Project completed as part of Foreo internship program*
*Total development time: ~2 days*
*Best achieved BLEU score: 47.54*
