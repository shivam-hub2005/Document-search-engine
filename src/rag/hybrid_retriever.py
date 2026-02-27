from src.rag.faiss_retriever import FAISSRetriever
from src.rag.retriever import SimpleRetriever

class HybridRetriever:
    def __init__(self, documents, model="mistral"):
        self.keyword_retriever = SimpleRetriever(documents, model=model)
        self.faiss_retriever = FAISSRetriever(documents, model=model)

    def retrieve(self, query, top_k=2):
        # keyword results
        keyword_results = self.keyword_retriever.retrieve(query, top_k=top_k)
        # semantic results
        semantic_results = self.faiss_retriever.retrieve(query, top_k=top_k)

        # merge results (remove duplicates, preserve order)
        combined = []
        for doc in keyword_results + semantic_results:
            if doc not in combined:
                combined.append(doc)

        return combined[:top_k]