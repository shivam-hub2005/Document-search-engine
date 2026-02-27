import streamlit as st
import os
import re
import requests
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.document_loader import DocumentLoader

# Extra imports for DOCX and OCR
from docx import Document
from PIL import Image
import pytesseract
import PyPDF2

st.set_page_config(page_title="Document Search Engine")
st.title("📄 Document Search Engine (Hybrid RAG + Mistral)")

uploaded_file = st.file_uploader(
    "Upload Document",
    type=["pdf", "txt", "docx", "jpg", "jpeg", "png"]
)

# 🔥 Ollama Mistral Function
def ask_ollama(question, context=None):
    url = "http://localhost:11434/api/generate"
    if context:
        prompt = f"""
        Answer the question using the provided document context.
        If answer is not in context, answer generally.

        Context:
        {context}

        Question:
        {question}
        """
    else:
        prompt = question

    payload = {
        "model": "mistral",
        "prompt": prompt,
        "stream": False
    }
    response = requests.post(url, json=payload)
    return response.json()["response"]

# 🔥 Universal loader
def load_text(file):
    ext = file.name.split(".")[-1].lower()
    text = ""

    if ext == "pdf":
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"

    elif ext == "txt":
        text = file.read().decode("utf-8")

    elif ext == "docx":
        doc = Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"

    elif ext in ["jpg", "jpeg", "png"]:
        image = Image.open(file)
        text = pytesseract.image_to_string(image)

    return text

if uploaded_file is not None:
    document_text = load_text(uploaded_file)
    st.success(f"File '{uploaded_file.name}' uploaded successfully!")

    # Sentence chunking - with empty check
    sentences = re.split(r'(?<=[.!?]) +', document_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    # Check if sentences were extracted
    if len(sentences) == 0:
        st.warning("⚠️ No valid sentences found in the document. Please upload a document with more text content.")
    else:
        st.info(f"📊 Found {len(sentences)} sentences in the document.")

    query = st.text_input("Enter your query:")

    if query and st.button("Run Query"):
        # Check if we have sentences to search in
        if len(sentences) == 0:
            st.error("❌ Cannot process query because no sentences were found in the document.")
            st.write("🤖 Answer from Mistral (General Knowledge):")
            answer = ask_ollama(query)
            st.write(answer)
        else:
            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform(sentences + [query])
            
            # FIXED: Check if vectors have proper shape
            if vectors.shape[0] > 1:  # At least 2 items (sentences + query)
                similarity = cosine_similarity(vectors[-1], vectors[:-1])

                best_match_index = np.argmax(similarity)
                best_score = similarity[0][best_match_index]
                context = sentences[best_match_index] if sentences else ""

                st.subheader("Result:")

                if best_score > 0.25 and context:
                    st.write("📄 Answer (Document + Mistral Enhanced):")
                    answer = ask_ollama(query, context)
                    st.write(answer)
                    st.caption(f"Context: {context}")
                    st.caption(f"Similarity Score: {best_score:.2f}")
                else:
                    st.write("🤖 Answer from Mistral (General Knowledge):")
                    answer = ask_ollama(query)
                    st.write(answer)
                    if context:
                        st.caption(f"Low similarity score ({best_score:.2f}) - using general knowledge")
            else:
                st.error("❌ Error in vector processing. Please try again.")