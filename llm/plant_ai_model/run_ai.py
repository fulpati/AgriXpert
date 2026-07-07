from transformers import BartForConditionalGeneration, BartTokenizer
import torch
import os

# 1. Get the path where this script is located
current_dir = os.path.dirname(__file__)

# 2. Load the model and tokenizer from the current directory
model = BartForConditionalGeneration.from_pretrained(current_dir)
tokenizer = BartTokenizer.from_pretrained(current_dir)

def get_diagnosis():
    # 3. User Input
    label = input("Enter Plant Label: ")
    query = f"Fetch details for: {label}"
    
    # 4. Generate Output
    inputs = tokenizer(query, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(inputs["input_ids"], max_length=512)
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 5. Output Results
    print("-" * 30)
    print(label)
    print("-" * 30)
    print(result.replace(" | ", "\n"))
    print("-" * 30)

if __name__ == "__main__":
    get_diagnosis()