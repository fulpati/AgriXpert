import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from class_names import class_names

# Load model
model = tf.keras.models.load_model("cnn/trained_plant_disease_model.keras")

img_path =r"F:\agrixpert\cnn\major_project\Plant_Disease_Dataset\test\test\AppleCedarRust1.JPG"  # add any plant leaf image here

img = image.load_img(img_path, target_size=(128,128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
predicted_disease = class_names[predicted_index]

print("Predicted class index:", predicted_index)

print("Predicted disease:", predicted_disease)