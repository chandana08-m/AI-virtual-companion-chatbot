import pandas as pd
import pickle
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

DATASET_PATH = r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\data\combined_dataset_cleaned.csv"
RAG_STORE_PATH = r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\rag_store.pkl"


df = pd.read_csv(DATASET_PATH)
df["user_input"] = df["user_input"].fillna("")
df["supporter_response"] = df["supporter_response"].fillna("")

dataset_inputs = df["user_input"].astype(str).tolist()

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(dataset_inputs, batch_size=16, convert_to_numpy=True, show_progress_bar=True)

# Normalize embeddings for cosine similarity
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# FAISS index for cosine similarity
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(np.array(embeddings, dtype="float32"))

# Save both index and dataset
with open(RAG_STORE_PATH, "wb") as f:
    pickle.dump((index, df), f)

print("RAG store built successfully.")
