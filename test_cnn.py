import os
import tensorflow as tf

model_path = os.path.join("cnn", "trained_plant_disease_model.keras")

model = tf.keras.models.load_model(model_path, compile=False)

print("Model Loaded Successfully!")
model.summary()