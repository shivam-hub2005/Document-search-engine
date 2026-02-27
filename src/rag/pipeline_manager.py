import json
from src.rag.retriever import SimpleRetriever
from src.rag.faiss_retriever import FAISSRetriever
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.rag_pipeline import RAGPipeline


class PipelineManager:
    def __init__(self, documents, config_path="config.json"):
        with open(config_path, "r") as f:
            config = json.load(f)

        self.model = config.get("model", "mistral")
        self.retriever_type = config.get("retriever_type", "hybrid")
        self.top_k = config.get("top_k", 2)

        self.keyword_retriever = SimpleRetriever(documents, model=self.model)
        self.faiss_retriever = FAISSRetriever(documents, model=self.model)
        self.hybrid_retriever = HybridRetriever(documents, model=self.model)

    def run(self, query):
        if self.retriever_type == "keyword":
            retriever = self.keyword_retriever
        elif self.retriever_type == "faiss":
            retriever = self.faiss_retriever
        else:
            retriever = self.hybrid_retriever

        rag = RAGPipeline(retriever, model=self.model)
        return rag.answer_query(query)