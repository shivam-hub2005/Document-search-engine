import json
from src.preprocessing.preprocess import clean_text
from src.indexing.indexer import load_index

def search(query, docs, index_path="data/index.json"):
    # Load index
    index = load_index(index_path)
    # Clean query
    tokens = clean_text(query)
    # Find matching docs
    results = set()
    for token in tokens:
        if token in index:
            results.update(index[token])
    # Return matched documents
    return [docs[doc_id] for doc_id in results]