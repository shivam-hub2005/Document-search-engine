import ollama

class RAGPipeline:
    def __init__(self, retriever, model="mistral"):
        self.retriever = retriever
        self.model = model

    def answer_query(self, query: str):
        context_docs = self.retriever.retrieve(query)
        context = "\n".join(context_docs)

        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}]
        )
        return response['message']['content']