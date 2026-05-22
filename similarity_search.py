import faiss
import numpy as np


def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings.astype('float32'))

    return index


def search_similar_images(index, query_embedding, top_k=5):

    query_embedding = np.array([query_embedding]).astype('float32')

    distances, indices = index.search(query_embedding, top_k)

    return distances, indices