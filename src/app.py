from src.data.documents import documents
from src.rag.pipeline_manager import PipelineManager

manager = PipelineManager(documents, config_path="config.json")

print("=== Keyword Pipeline ===")
print(manager.run("AI"))

print("\n=== Faiss Pipeline ===")
print(manager.run("machine learning"))

print("\n=== Hybrid Pipeline ===")
print(manager.run("What is AI?"))