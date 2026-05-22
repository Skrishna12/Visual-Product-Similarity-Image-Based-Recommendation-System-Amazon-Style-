import numpy as np
from keras.preprocessing import image
from keras.applications.resnet50 import preprocess_input


def preprocess_image(img_path):

    # Load image
    img = image.load_img(img_path, target_size=(224, 224))

    # Convert image to array
    img_array = image.img_to_array(img)

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocess image
    img_array = preprocess_input(img_array)

    return img_array