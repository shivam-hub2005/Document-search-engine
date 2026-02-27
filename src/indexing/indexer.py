import json
from src.preprocessing.preprocess import clean_text

def build_index(docs):
    index = {}
    for doc_id, text in enumerate(docs):
        tokens = clean_text(text)
        for token in tokens:
            if token not in index:
                index[token] = []
            index[token].append(doc_id)
    return index

def save_index(index, filepath="data/index.json"):
    with open(filepath, "w") as f:
        json.dump(index, f)

def load_index(filepath="data/index.json"):
    with open(filepath, "r") as f:
        return json.load(f)