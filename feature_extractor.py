from keras.applications.resnet50 import ResNet50
from keras.layers import GlobalMaxPooling2D
from keras.models import Sequential
import numpy as np
from numpy.linalg import norm


# Load pretrained ResNet50 model
model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Create feature extractor model
model = Sequential([
    model,
    GlobalMaxPooling2D()
])

# Prevent training
model.trainable = False


def extract_features(preprocessed_img):
    """
    Extract image embeddings using ResNet50
    """

    # Generate embeddings
    result = model.predict(preprocessed_img).flatten()

    # Normalize embeddings
    normalized_result = result / norm(result)

    return normalized_result