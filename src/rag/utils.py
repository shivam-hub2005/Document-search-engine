import ollama
import numpy as np

def get_embedding(text, model="mistral"):
    response = ollama.embeddings(model=model, prompt=text)
    return np.array(response["embedding"])

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))