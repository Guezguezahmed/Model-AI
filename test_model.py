"""
Test script for the trained Prompt Refiner AI model
Run this after moving model files to trained_model/ folder
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

# Path to your downloaded model (absolute path for Windows)
MODEL_PATH = r"C:\Users\Ahmed\Desktop\Work\AI_prompts\trained_model_folder"

# Verify folder exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model folder not found at: {MODEL_PATH}")
    print(f"Please make sure you moved all 7 files there!")
    exit()

print("🔄 Loading model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, local_files_only=True)
    print("✅ Model loaded successfully!\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nMake sure you moved all 7 files to ./trained_model/ folder")
    exit()

def refine_prompt(user_input):
    """
    Refine a raw prompt idea into a structured prompt
    """
    # Add instruction prefix
    input_text = f"Refine this prompt / Affine ce prompt: {user_input}"
    
    # Tokenize
    inputs = tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True)
    
    # Generate
    outputs = model.generate(
        **inputs,
        max_length=512,
        num_beams=4,
        early_stopping=True,
        temperature=0.7
    )
    
    # Decode and return
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# Test cases
print("="*80)
print("🧪 TESTING YOUR TRAINED MODEL")
print("="*80)

# French tests
print("\n🇫🇷 FRENCH TESTS:\n")

test_cases_fr = [
    "Crée un assistant pour apprendre le japonais",
    "Aide pour écrire un CV professionnel",
    "Script de présentation de vente pour un produit tech"
]

for i, test in enumerate(test_cases_fr, 1):
    print(f"\n--- Test {i} ---")
    print(f"📝 Input: {test}")
    result = refine_prompt(test)
    print(f"✨ Output:\n{result}")
    print("-"*80)

# English tests
print("\n\n🇬🇧 ENGLISH TESTS:\n")

test_cases_en = [
    "Create a chatbot for mental health support",
    "Help write a LinkedIn post about AI trends",
    "Generate a workout plan for beginners"
]

for i, test in enumerate(test_cases_en, 1):
    print(f"\n--- Test {i} ---")
    print(f"📝 Input: {test}")
    result = refine_prompt(test)
    print(f"✨ Output:\n{result}")
    print("-"*80)

# Interactive mode
print("\n\n💬 INTERACTIVE MODE")
print("="*80)
print("Type your prompt ideas (in French or English) and see them refined!")
print("Type 'quit' to exit\n")

while True:
    user_input = input("Your prompt idea: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\n👋 Goodbye!")
        break
    
    if not user_input:
        continue
    
    print("\n✨ Refined prompt:")
    print(refine_prompt(user_input))
    print("\n" + "-"*80 + "\n")
