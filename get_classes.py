import tensorflow as tf

dataset = tf.keras.utils.image_dataset_from_directory(
    r"F:\agrixpert\cnn\major_project\Plant_Disease_Dataset\train",
    image_size=(128,128),
    batch_size=32
)

print(dataset.class_names)