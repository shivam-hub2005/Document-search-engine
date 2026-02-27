import faiss
import numpy as np
import ollama

class FAISSRetriever:
    def __init__(self, documents, model="mistral"):
        self.documents = documents
        self.model = model
        self.embeddings = [self.get_embedding(doc) for doc in documents]

        # Convert embeddings to numpy array
        self.index = faiss.IndexFlatL2(len(self.embeddings[0]))
        self.index.add(np.array(self.embeddings).astype('float32'))

    def get_embedding(self, text):
        response = ollama.embeddings(model=self.model, prompt=text)
        return np.array(response["embedding"])

    def retrieve(self, query, top_k=2):
        query_emb = self.get_embedding(query).astype('float32')
        distances, indices = self.index.search(np.array([query_emb]), top_k)
        return [self.documents[i] for i in indices[0]]