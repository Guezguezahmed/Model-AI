# Prompt Refiner AI - FLAN-T5 Training

> **Fine-tune FLAN-T5 to transform raw prompt ideas into professional, structured prompts**

## 📋 Project Overview

This project contains the ML training pipeline for a Prompt Refiner AI that automatically transforms raw text ideas into professional, structured prompts using a fine-tuned FLAN-T5 model.

**Input**: "create a chatbot for cooking"

**Output**: Structured prompt with:
- **Role**: The persona/role for the AI
- **Context**: Background information
- **Task**: Specific objective
- **Constraints**: Limitations and requirements
- **Variables**: Dynamic elements
- **Format**: Output structure

## 🏗️ Project Structure

```
AI_prompts/
├── research_and_training/    # ML Training Pipeline
│   ├── notebooks/           # Jupyter notebooks for Kaggle/Colab
│   ├── scripts/             # Training & preprocessing scripts
│   │   └── validate_dataset.py
│   ├── data/                # Dataset management
│   │   ├── raw/            # Original JSON datasets
│   │   │   └── dataset.json
│   │   └── processed/      # Tokenized & preprocessed data
│   ├── models/              # Saved model checkpoints
│   ├── configs/             # Training configurations
│   └── tests/               # Unit tests for training pipeline
│
└── docs/                     # Documentation
    └── GETTING_STARTED.md   # Complete training guide
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+**
- **PyTorch 2.0+**
- **Hugging Face Transformers**
- **Kaggle or Google Colab account** (for GPU training)

### Step 1: Prepare Your Dataset

1. Expand the dataset in `research_and_training/data/raw/dataset.json`:

```json
[
  {
    "input": "create an AI that writes emails",
    "output": "Role: You are a professional email writing assistant...\nContext: ...\nTask: ..."
  }
]
```

**Aim for 100-500 examples** covering various use cases.

2. Validate your dataset:
```bash
python research_and_training/scripts/validate_dataset.py
```

### Step 2: Train on Kaggle or Google Colab

See detailed instructions in **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)**

#### Quick Training (Kaggle)

1. Upload `dataset.json` to Kaggle
2. Create new notebook with GPU enabled
3. Run training code:

```python
!pip install transformers datasets accelerate

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer
# ... see GETTING_STARTED.md for complete code
```

4. Download trained model files

#### Quick Training (Google Colab)

Same process as Kaggle, just upload to Colab instead.

### Step 3: Use Your Trained Model

After training, you'll have:
- `config.json`
- `pytorch_model.bin` or `model.safetensors`
- `tokenizer_config.json`
- `special_tokens_map.json`

These files can be integrated into your existing backend to serve the model.

## 📊 Dataset Format

Your dataset should be a JSON array with input/output pairs:

```json
[
  {
    "input": "raw prompt idea",
    "output": "Role: ...\n\nContext: ...\n\nTask: ...\n\nConstraints:\n...\n\nVariables:\n...\n\nFormat:\n..."
  }
]
```

### Quality Guidelines

Each output should include:
- **Clear role definition** - Who is the AI?
- **Relevant context** - Background information
- **Specific task** - What should be done?
- **Practical constraints** - Limitations and rules
- **Useful variables** - Dynamic placeholders
- **Structured format** - How to present output

## 🧪 Dataset Validation

Run the validation script before training:

```bash
cd research_and_training
python scripts/validate_dataset.py
```

This will check:
- JSON format validity
- Required fields (input/output)
- Length constraints
- Structure quality
- Dataset statistics

## 📚 Documentation

- **[GETTING_STARTED.md](docs/GETTING_STARTED.md)** - Complete step-by-step training guide
- **[research_and_training/README.md](research_and_training/README.md)** - Training workflow details

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | FLAN-T5 (Base or Small) |
| ML Framework | PyTorch, Hugging Face Transformers |
| Training Platform | Kaggle / Google Colab |
| Data Format | JSON |

## 🎯 Training Options

### FLAN-T5 Small (Recommended for Quick Start)
- **Size**: 80M parameters
- **Training time**: ~30 minutes on GPU
- **Memory**: ~4GB GPU
- **Quality**: Good for most use cases

### FLAN-T5 Base (Recommended for Production)
- **Size**: 250M parameters
- **Training time**: ~1-2 hours on GPU
- **Memory**: ~8GB GPU
- **Quality**: Better refinement quality

## 📖 Next Steps

1. ✅ **Expand your dataset** - Add more examples to `dataset.json`
2. ✅ **Validate dataset** - Run validation script
3. ✅ **Train on Kaggle/Colab** - Follow the guide
4. ✅ **Download model** - Save trained files
5. ✅ **Integrate with your backend** - Use the model in your app

## 🆘 Troubleshooting

**Issue**: Out of memory during training
- **Solution**: Use FLAN-T5 Small or reduce batch size to 4

**Issue**: Model outputs generic responses
- **Solution**: Add more diverse, high-quality examples to dataset

**Issue**: Training is slow
- **Solution**: Ensure GPU is enabled in Kaggle/Colab settings

## 📄 License

[Add your license here]

## 👤 Author

Ahmed - AI Prompt Engineering Automation
