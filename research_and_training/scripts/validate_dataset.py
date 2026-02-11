"""
Dataset validation script for Prompt Refiner AI
Ensures dataset format and quality before training
"""

import json
import sys
from pathlib import Path

def validate_dataset(file_path: str):
    """
    Validate the dataset JSON file
    
    Args:
        file_path: Path to dataset.json
    """
    print(f"📁 Loading dataset from: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: File not found: {file_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON format: {e}")
        sys.exit(1)
    
    print(f"✓ Total examples: {len(data)}")
    
    if len(data) == 0:
        print("❌ Error: Dataset is empty")
        sys.exit(1)
    
    # Validate each example
    errors = []
    warnings = []
    
    for i, item in enumerate(data):
        # Check required fields
        if 'input' not in item:
            errors.append(f"Item {i}: Missing 'input' field")
        if 'output' not in item:
            errors.append(f"Item {i}: Missing 'output' field")
        
        if 'input' in item:
            # Check input length
            if len(item['input']) < 10:
                warnings.append(f"Item {i}: Input is very short ({len(item['input'])} chars)")
            if len(item['input']) > 500:
                warnings.append(f"Item {i}: Input is very long ({len(item['input'])} chars)")
        
        if 'output' in item:
            # Check output length
            if len(item['output']) < 50:
                warnings.append(f"Item {i}: Output is very short ({len(item['output'])} chars)")
            
            # Check if output contains expected structure keywords
            output_lower = item['output'].lower()
            if 'role:' not in output_lower:
                warnings.append(f"Item {i}: Output missing 'Role:' section")
            if 'task:' not in output_lower:
                warnings.append(f"Item {i}: Output missing 'Task:' section")
    
    # Report errors
    if errors:
        print(f"\n❌ Found {len(errors)} errors:")
        for error in errors[:10]:  # Show first 10
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        sys.exit(1)
    
    # Report warnings
    if warnings:
        print(f"\n⚠️  Found {len(warnings)} warnings:")
        for warning in warnings[:10]:  # Show first 10
            print(f"  - {warning}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more")
    
    # Calculate statistics
    avg_input_len = sum(len(item['input']) for item in data) / len(data)
    avg_output_len = sum(len(item['output']) for item in data) / len(data)
    
    print("\n📊 Dataset Statistics:")
    print(f"  - Total examples: {len(data)}")
    print(f"  - Average input length: {avg_input_len:.1f} characters")
    print(f"  - Average output length: {avg_output_len:.1f} characters")
    
    # Quality recommendations
    print("\n💡 Recommendations:")
    if len(data) < 100:
        print("  ⚠️  Dataset is small. Aim for at least 100-500 examples for better results.")
    elif len(data) < 500:
        print("  ✓ Dataset size is good. More examples will improve quality.")
    else:
        print("  ✓ Dataset size is excellent!")
    
    print("\n✅ Dataset validation passed!")
    return True

if __name__ == "__main__":
    # Default path
    dataset_path = Path(__file__).parent.parent / "data" / "raw" / "dataset.json"
    
    # Allow custom path as argument
    if len(sys.argv) > 1:
        dataset_path = Path(sys.argv[1])
    
    validate_dataset(str(dataset_path))
