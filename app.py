import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("vector.index")

with open("documents.pkl", "rb") as f:
    documents = pickle.load(f)

st.title("RAG Chatbot")

query = st.text_input("Ask a question")

if query:

    query_embedding = model.encode([query])

    D, I = index.search(np.array(query_embedding), k=3)

    context = "\n".join([documents[i] for i in I[0]])

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    response = ollama.chat(
        model="llama2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    st.subheader("Answer")
    st.write(response["message"]["content"])