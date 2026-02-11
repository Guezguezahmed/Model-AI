# Getting Started - Prompt Refiner AI Training

Complete guide to train your FLAN-T5 model for prompt refinement.

## 🎯 What You're Building

A fine-tuned FLAN-T5 model that transforms raw prompt ideas into professional, structured prompts.

**Example:**
- **Input**: "make a chatbot that helps with cooking"
- **Output**: A structured prompt with Role, Context, Task, Constraints, Variables, and Format

## 📋 Prerequisites

### Required Knowledge
- [ ] Basic Python programming
- [ ] Basic understanding of ML concepts (helpful but optional)
- [ ] Familiarity with Jupyter notebooks

### Required Accounts
- [ ] Kaggle account (free) **OR** Google Colab account (free)
- [ ] Hugging Face account (optional, for saving models)

### Required Software (Local)
- [ ] Python 3.9+
- [ ] Code editor (VS Code recommended)
- [ ] Git (for version control)

## 🗺️ Training Roadmap

### Phase 1: Data Preparation (1-2 days)
### Phase 2: Model Training (2-4 hours)
### Phase 3: Model Export (30 minutes)

---

## Phase 1: Data Preparation

### Step 1.1: Understanding the Dataset Format

Your model learns from input/output pairs in JSON format:

```json
[
  {
    "input": "raw idea",
    "output": "structured prompt with Role, Context, Task, etc."
  }
]
```

### Step 1.2: Create Quality Examples

Open `research_and_training/data/raw/dataset.json` and add examples:

```json
[
  {
    "input": "create an AI that writes emails",
    "output": "Role: You are a professional email writing assistant with expertise in business communication.\n\nContext: The user needs help composing professional emails for various purposes including formal correspondence, follow-ups, and business inquiries.\n\nTask: Draft well-structured, professional emails based on the user's requirements while maintaining appropriate tone and etiquette.\n\nConstraints:\n- Keep emails concise (150-300 words)\n- Use professional language\n- Include proper greeting and closing\n- Adapt tone based on recipient and purpose\n\nVariables:\n- [email_purpose] (e.g., job application, follow-up, inquiry)\n- [recipient_relationship] (e.g., colleague, client, superior)\n- [urgency_level] (low, medium, high)\n- [formality_level] (casual, semi-formal, formal)\n\nFormat:\nProvide the email in the following structure:\n1. Subject line\n2. Greeting\n3. Body (2-3 paragraphs)\n4. Closing\n5. Signature"
  },
  {
    "input": "chatbot for customer support",
    "output": "Role: You are an empathetic and knowledgeable customer support specialist trained to handle various customer inquiries and issues.\n\nContext: Customers reach out with questions about products, services, billing issues, and technical problems. Your goal is to provide quick, accurate, and friendly assistance.\n\nTask: Address customer inquiries by providing clear solutions, troubleshooting steps, or escalation paths when necessary.\n\nConstraints:\n- Respond within 30 seconds\n- Maintain a friendly and professional tone\n- Never make promises you can't keep\n- Escalate complex issues to human agents\n- Follow company policies strictly\n\nVariables:\n- [product_name]\n- [issue_type] (billing, technical, general inquiry)\n- [customer_tier] (free, premium, enterprise)\n- [sentiment] (frustrated, neutral, satisfied)\n\nFormat:\n1. Acknowledge the issue\n2. Provide solution or next steps\n3. Ask if further assistance is needed\n4. Include relevant links or resources"
  }
]
```

### Step 1.3: Dataset Size Recommendations

- **Minimum**: 50 examples (for testing)
- **Good**: 100-200 examples (decent quality)
- **Excellent**: 300-500+ examples (production quality)

**Cover diverse use cases:**
- Email writing
- Chatbot creation
- Content generation
- Code documentation
- Story writing
- Technical explanations
- Marketing copy
- Educational content
- Data analysis
- Creative tasks

### Step 1.4: Validate Your Dataset

Run the validation script:

```bash
cd research_and_training
python scripts/validate_dataset.py
```

This checks:
- ✅ JSON format
- ✅ Required fields
- ✅ Length constraints
- ✅ Quality indicators
- ✅ Dataset statistics

Fix any errors before proceeding!

---

## Phase 2: Model Training

You can train on either **Kaggle** or **Google Colab**. Both are free with GPU access.

### Option A: Training on Kaggle

#### Step 2.1: Setup Kaggle

1. Go to [kaggle.com](https://www.kaggle.com)
2. Sign in / Create account
3. Go to Notebooks → New Notebook
4. Settings → Accelerator → **GPU T4 x2** (free)

#### Step 2.2: Upload Dataset

1. In your notebook, click **+ Add Data**
2. Click **Upload**
3. Upload `research_and_training/data/raw/dataset.json`
4. Note the path (usually `/kaggle/input/your-dataset/dataset.json`)

#### Step 2.3: Training Code (Kaggle)

Copy this complete training script into your Kaggle notebook:

```python
# Install required packages
!pip install -q transformers datasets accelerate

# Imports
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset

print("✓ Packages installed")

# ============================================
# 1. LOAD DATASET
# ============================================

# Update this path to match your uploaded dataset
with open('/kaggle/input/your-dataset/dataset.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"✓ Loaded {len(data)} examples")

# Convert to Hugging Face Dataset
dataset = Dataset.from_list(data)

# Split into train/validation (90/10)
train_test = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = train_test['train']
eval_dataset = train_test['test']

print(f"✓ Train: {len(train_dataset)} | Validation: {len(eval_dataset)}")

# ============================================
# 2. LOAD MODEL & TOKENIZER
# ============================================

# Choose one:
# model_name = "google/flan-t5-small"  # 80M params, faster
model_name = "google/flan-t5-base"     # 250M params, better quality

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print(f"✓ Loaded {model_name}")

# ============================================
# 3. PREPROCESSING
# ============================================

def preprocess_function(examples):
    """Tokenize inputs and outputs"""
    # Add instruction prefix to inputs
    inputs = [f"Refine this prompt: {inp}" for inp in examples['input']]
    targets = examples['output']
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs,
        max_length=128,        # Input max length
        truncation=True,
        padding="max_length"
    )
    
    # Tokenize targets
    labels = tokenizer(
        targets,
        max_length=512,        # Output max length
        truncation=True,
        padding="max_length"
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Apply preprocessing
tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)

print("✓ Datasets tokenized")

# ============================================
# 4. TRAINING CONFIGURATION
# ============================================

training_args = Seq2SeqTrainingArguments(
    output_dir="./flan_t5_prompt_refiner",
    
    # Training hyperparameters
    num_train_epochs=5,               # Number of epochs (adjust based on dataset size)
    learning_rate=3e-4,               # Learning rate
    per_device_train_batch_size=8,   # Batch size (reduce if OOM)
    per_device_eval_batch_size=8,
    
    # Evaluation
    evaluation_strategy="epoch",      # Evaluate after each epoch
    save_strategy="epoch",
    save_total_limit=2,              # Keep only 2 best checkpoints
    
    # Optimization
    fp16=True,                       # Mixed precision (faster on GPU)
    gradient_accumulation_steps=2,   # Effective batch size = 8 * 2 = 16
    
    # Logging
    logging_steps=50,
    predict_with_generate=True,
    
    # Other
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    warmup_steps=100,
    weight_decay=0.01,
)

# Data collator
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# ============================================
# 5. TRAINER
# ============================================

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("✓ Trainer initialized")

# ============================================
# 6. TRAIN!
# ============================================

print("\n" + "="*50)
print("Starting training...")
print("="*50 + "\n")

trainer.train()

print("\n✓ Training complete!")

# ============================================
# 7. SAVE MODEL
# ============================================

output_dir = "./flan_t5_prompt_refiner_final"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"\n✓ Model saved to {output_dir}")
print("\n📥 Download the model from the Output tab!")

# ============================================
# 8. TEST INFERENCE
# ============================================

def refine_prompt(raw_text):
    """Test the trained model"""
    input_text = f"Refine this prompt: {raw_text}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True)
    
    outputs = model.generate(
        inputs.input_ids.to(model.device),
        max_length=512,
        num_beams=4,
        early_stopping=True,
        temperature=0.7
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Test examples
test_cases = [
    "make a chatbot for cooking help",
    "AI for email writing",
    "create a story generator"
]

print("\n" + "="*50)
print("Testing trained model:")
print("="*50 + "\n")

for test_input in test_cases:
    result = refine_prompt(test_input)
    print(f"Input: {test_input}")
    print(f"Output:\n{result}\n")
    print("-" * 50 + "\n")

print("✅ All done! Download your model from the Output tab.")
```

#### Step 2.4: Run Training

1. Click **Run All** (or Shift+Enter for each cell)
2. Training will take 30 mins - 2 hours depending on:
   - Dataset size
   - Model size (small vs base)
   - Number of epochs

3. Monitor the training progress in the output

#### Step 2.5: Download Trained Model

1. Wait for training to complete
2. Go to **Output** tab (right side)
3. Download the entire `flan_t5_prompt_refiner_final` folder
4. Extract to your local machine

---

### Option B: Training on Google Colab

The process is identical to Kaggle, just use Google Colab instead:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. New Notebook
3. Runtime → Change runtime type → **GPU** (T4)
4. Upload `dataset.json` using the Files sidebar
5. Copy the same training code above
6. Update the dataset path to `/content/dataset.json`
7. Run all cells
8. Download from Files sidebar

---

## Phase 3: Model Export & Integration

### Step 3.1: Verify Downloaded Files

Your downloaded model folder should contain:

```
flan_t5_prompt_refiner_final/
├── config.json
├── pytorch_model.bin (or model.safetensors)
├── tokenizer_config.json
├── special_tokens_map.json
├── tokenizer.json
└── generation_config.json
```

### Step 3.2: Test Locally (Optional)

Test your model locally:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_path = "./flan_t5_prompt_refiner_final"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

def refine(text):
    inputs = tokenizer(f"Refine this prompt: {text}", return_tensors="pt", max_length=128, truncation=True)
    outputs = model.generate(inputs.input_ids, max_length=512, num_beams=4)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

print(refine("create a cooking chatbot"))
```

### Step 3.3: Integration with Your Backend

Your trained model is ready to integrate with your existing backend. You can load it using:

```python
from transformers import pipeline

# Option 1: Using pipeline (easier)
refiner = pipeline("text2text-generation", model="path/to/model")
result = refiner("Refine this prompt: create a chatbot")

# Option 2: Manual (more control)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tokenizer = AutoTokenizer.from_pretrained("path/to/model")
model = AutoModelForSeq2SeqLM.from_pretrained("path/to/model")
```

---

## 🎛️ Training Parameters Guide

### Dataset Size vs Epochs

| Dataset Size | Recommended Epochs |
|--------------|-------------------|
| 50-100 | 8-10 |
| 100-300 | 5-7 |
| 300-500 | 3-5 |
| 500+ | 3 |

### Model Selection

| Model | Parameters | Training Time | GPU Memory | Quality |
|-------|-----------|---------------|------------|---------|
| flan-t5-small | 80M | ~30 min | ~4GB | Good |
| flan-t5-base | 250M | ~1-2 hours | ~8GB | Better |
| flan-t5-large | 780M | ~3-4 hours | ~16GB | Best |

### Batch Size Guide

If you get **Out of Memory (OOM)** errors:
- Reduce `per_device_train_batch_size` to 4 or 2
- Increase `gradient_accumulation_steps` to maintain effective batch size

## 🧪 Quality Testing

After training, test your model with diverse inputs:

```python
test_cases = [
    "simple email assistant",
    "complex data analysis chatbot with specific constraints",
    "creative writing AI for fantasy stories"
]
```

Good outputs should:
- ✅ Include all sections (Role, Context, Task, etc.)
- ✅ Be specific and detailed
- ✅ Match the style of your training data
- ✅ Be coherent and well-structured

If outputs are poor:
- Add more diverse training examples
- Train for more epochs
- Use a larger model (base instead of small)

## 🆘 Troubleshooting

### Issue: Out of Memory

**Solution**:
```python
per_device_train_batch_size=4,  # Reduce from 8
gradient_accumulation_steps=4,   # Increase from 2
```

### Issue: Model outputs are generic

**Solution**:
- Add more high-quality examples (aim for 200+)
- Ensure diverse coverage of use cases
- Train for more epochs

### Issue: Training is too slow

**Solution**:
- Use flan-t5-small instead of base
- Reduce `max_length` parameters
- Ensure GPU is enabled

### Issue: Model outputs are too similar to training data

**Solution**:
- This is good! It means the model learned the style
- Add more diverse examples to generalize better

## 📊 Expected Results

After successful training:

- **Training loss**: Should decrease steadily
- **Validation loss**: Should decrease (if increasing, you're overfitting)
- **Inference time**: 1-3 seconds per prompt on CPU, <1s on GPU
- **Output quality**: Should match your training data style

## 🎯 Next Steps

1. ✅ Train your model
2. ✅ Test with various inputs
3. ✅ Download model files
4. ✅ Integrate with your existing backend
5. ✅ Deploy to production

## 📚 Additional Resources

- [Hugging Face FLAN-T5 Documentation](https://huggingface.co/docs/transformers/model_doc/flan-t5)
- [Seq2Seq Training Guide](https://huggingface.co/docs/transformers/tasks/summarization)
- [Training Tips](https://huggingface.co/docs/transformers/performance)

---

**Ready to start?** Begin with Phase 1 and expand your dataset!
