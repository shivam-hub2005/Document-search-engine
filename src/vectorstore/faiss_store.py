import faiss
import numpy as np
from src.embeddings.embedder import get_embedding

class VectorStore:
    def __init__(self, dim=384):  # embedding size for MiniLM
        self.index = faiss.IndexFlatL2(dim)
        self.docs = []

    def add_document(self, text):
        embedding = get_embedding(text)
        self.index.add(np.array([embedding]))
        self.docs.append(text)

    def search(self, query, k=3):
        query_emb = get_embedding(query)
        D, I = self.index.search(np.array([query_emb]), k)
        return [self.docs[i] for i in I[0]]