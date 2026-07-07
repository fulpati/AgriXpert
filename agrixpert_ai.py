import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from class_names import class_names
import json

# ------------------------------
# Load CNN model
# ------------------------------
cnn_model = tf.keras.models.load_model("cnn/trained_plant_disease_model.keras")

# ------------------------------
# Load disease knowledge base
# ------------------------------
with open("disease_info.json", "r") as f:
    disease_db = json.load(f)

# ------------------------------
# Load LLM
# ------------------------------
model_name = "google/flan-t5-large"

print("Loading LLM tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading LLM model...")
llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# ------------------------------
# Load and preprocess image
# ------------------------------
img_path = r"F:\agrixpert\cnn\major_project\Plant_Disease_Dataset\train\Apple___Apple_scab\1bcc3b5d-7e00-43fb-983e-95ae271a715b___FREC_Scab 3061_90deg.JPG"

img = image.load_img(img_path, target_size=(128,128))
img_array = image.img_to_array(img)

img_array = img_array.astype("float32")

img_array = np.expand_dims(img_array, axis=0)

# ------------------------------
# CNN Prediction
# ------------------------------
prediction = cnn_model.predict(img_array)[0]

top_indices = prediction.argsort()[-3:][::-1]
top_values = prediction[top_indices]

# normalize top predictions
top_values = top_values / np.sum(top_values)

print("\nTop Predictions:")

for i, idx in enumerate(top_indices):
    name = class_names[idx].replace("___"," ").replace("_"," ")
    conf = top_values[i] * 100
    print(f"{i+1}. {name} — {conf:.2f}%")

# ------------------------------
# Best prediction
# ------------------------------
predicted_index = top_indices[0]
confidence = prediction[predicted_index] * 100

disease = class_names[predicted_index]
parts = disease.split("___")

plant = parts[0].replace("_", " ")
disease_name = parts[1].replace("_", " ")

# Remove duplicate plant names
if plant.lower() in disease_name.lower():
    disease_clean = disease_name.title()
else:
    disease_clean = f"{plant} {disease_name}".title()
disease_clean = disease_clean.replace("_", " ")
disease_clean = disease_clean.replace(",", "")

print("\nDetected Disease:", disease_clean)
print(f"Confidence: {confidence:.2f}%")

# ------------------------------
# Confidence check
# ------------------------------
if confidence < 30:
    print("⚠ The model has low confidence. Results may not be fully accurate.")

# ------------------------------
# Retrieve knowledge base info
# ------------------------------
info = disease_db.get(disease_clean, {
    "description": "",
    "symptoms": "",
    "treatment": "",
    "prevention": ""
})

# ------------------------------
# LLM Prompt
# ------------------------------
prompt = f"""
You are an expert agricultural assistant helping farmers understand plant diseases.

Disease detected: {disease_clean}

Use ONLY the information provided below.

Description: {info['description']}
Symptoms: {info['symptoms']}
Treatment: {info['treatment']}
Prevention: {info['prevention']}

Write a clear explanation using this structure:

Disease Name: {disease_clean}

Explanation:
Explain the disease in 2 sentences.

Symptoms:
List the main symptoms clearly.

Treatment:
Explain how the disease can be treated.

Prevention:
Explain how farmers can prevent the disease.
"""

inputs = tokenizer(prompt, return_tensors="pt")

outputs = llm_model.generate(
    **inputs,
    max_new_tokens=200,
    min_new_tokens=80,
    num_beams=4,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    early_stopping=True
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

# ------------------------------
# Final output
# ------------------------------
print("\nDisease Information:\n")
print(response)