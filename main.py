import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_features
from utils.similarity_search import (
    build_faiss_index,
    search_similar_images
)


# Load embeddings
embeddings = pickle.load(
    open("embeddings/embeddings.pkl", "rb")
)

# Load image paths
image_paths = pickle.load(
    open("embeddings/image_paths.pkl", "rb")
)

# Build FAISS index
index = build_faiss_index(embeddings)

print("FAISS index built successfully!")

# Query image
query_image = image_paths[0]

# Preprocess query image
processed_img = preprocess_image(query_image)

# Extract query embedding
query_embedding = extract_features(processed_img)

# Search similar images
distances, indices = search_similar_images(
    index,
    query_embedding,
    top_k=5
)

print("Top similar images:")

# Display results
plt.figure(figsize=(15, 10))

for i, idx in enumerate(indices[0]):

    similar_image = image_paths[idx]

    img = plt.imread(similar_image)

    plt.subplot(1, 5, i + 1)

    plt.imshow(img)

    plt.axis("off")

plt.show()