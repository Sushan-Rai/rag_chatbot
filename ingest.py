from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
metadata = []

DATA_FOLDER = "data"

for file in os.listdir(DATA_FOLDER):
    if file.endswith(".pdf"):
        path = os.path.join(DATA_FOLDER, file)

        reader = PdfReader(path)

        text = ""
        for page in reader.pages:
            text += page.extract_text()

        chunks = text.split("\n")

        for chunk in chunks:
            if len(chunk.strip()) > 30:
                documents.append(chunk)
                metadata.append(file)

embeddings = model.encode(documents)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index, "vector.index")

with open("documents.pkl", "wb") as f:
    pickle.dump(documents, f)

print("Embeddings stored successfully!")