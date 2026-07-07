from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-large"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

disease = "Cherry Powdery Mildew"

prompt = f"""
You are an agricultural expert.

A plant disease called "{disease}" has been detected in a crop.

Explain the disease for farmers using these sections:

Symptoms:
Causes:
Treatment:
Prevention:

Write 2-3 sentences for each section.
Avoid repeating words.
"""

inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=250,
    num_beams=4,
    no_repeat_ngram_size=3,
    early_stopping=True
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\nLLM RESPONSE:\n")
print(response)