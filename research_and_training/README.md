# Research & Training

Machine Learning training pipeline for Prompt Refiner AI.

## Directory Structure

- `notebooks/` - Jupyter notebooks for Kaggle training
- `scripts/` - Python scripts for data processing and validation
- `data/`
  - `raw/` - Original dataset JSON files
  - `processed/` - Tokenized and preprocessed data
- `models/` - Saved model checkpoints (not tracked in git)
- `configs/` - Training configuration files
- `tests/` - Unit tests for training pipeline

## Quick Start

### 1. Validate Dataset

```bash
python scripts/validate_dataset.py
```

### 2. Train on Kaggle

- Upload `data/raw/dataset.json` to Kaggle
- Create new notebook
- Copy training code from `notebooks/train_flan_t5.ipynb`
- Enable GPU accelerator
- Run training (5-10 epochs)

### 3. Download Model

After training:
- Download model files from Kaggle output
- Extract to `../backend_api/app/models/flan_t5_prompt_refiner/`

## Dataset Format

```json
[
  {
    "input": "raw prompt idea",
    "output": "Role: ...\nContext: ...\nTask: ..."
  }
]
```

## Model Selection

- **FLAN-T5 Small** (80M params) - Faster training, smaller model
- **FLAN-T5 Base** (250M params) - Better quality, recommended

Choose based on your computational resources and quality needs.
