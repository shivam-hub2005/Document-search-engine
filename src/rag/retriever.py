from src.rag.utils import get_embedding, cosine_similarity

class SimpleRetriever:
    def __init__(self, documents, model="mistral"):
        self.documents = documents
        self.model = model
        self.embeddings = [get_embedding(doc, model=self.model) for doc in documents]

    def retrieve(self, query, top_k=2):
        query_emb = get_embedding(query, model=self.model)
        sims = [cosine_similarity(query_emb, emb) for emb in self.embeddings]
        ranked = sorted(zip(self.documents, sims), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]