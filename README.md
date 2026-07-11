# 🌱 AgriXpert

AgriXpert is an AI-powered plant disease detection and crop assistance system. It combines a Convolutional Neural Network (CNN) for image-based disease prediction with a Large Language Model (LLM) to provide detailed disease information and recommendations.

## Features

- 🌿 Detects plant diseases from leaf images
- 🤖 AI-powered disease explanation using an LLM
- 📋 Displays disease details and recommendations
- 🖥️ Simple and interactive interface

## Technologies Used

- Python
- TensorFlow / Keras
- Transformers
- Flask
- CNN
- Hugging Face Transformers

## Project Structure

```
AgriXpert/
│
├── app.py
├── agrixpert_ai.py
├── cnn/
├── llm/
├── assests/
├── disease_info.json
├── predict_disease.py
└── requirements.txt
```

## Installation

1. Clone the repository

```bash
git clone https://github.com/fulpati/AgriXpert.git
```

2. Navigate to the project

```bash
cd AgriXpert
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Download the required LLM model (`model.safetensors`) separately and place it inside:

```
llm/plant_ai_model/
```

5. Run the application

```bash
python app.py
```

## Note

The `model.safetensors` file is not included in this repository because it exceeds GitHub's file size limit.

## Author

**Fulpati Shravani**