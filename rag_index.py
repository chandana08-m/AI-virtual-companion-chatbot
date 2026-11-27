import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from tqdm import tqdm

# -------------------------------
# 1️⃣ Load CSV
# -------------------------------
csv_path = r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\data\combined_dataset_cleaned"
df = pd.read_csv(csv_path)

print("Total rows in CSV:", len(df))

# Ensure 'user_input' column exists
assert "user_input" in df.columns, "CSV must have 'user_input' column"

# Truncate long text (optional)
df["user_input"] = df["user_input"].astype(str).apply(lambda x: x[:400])

# -------------------------------
# 2️⃣ Load embedding model
# -------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------------
# 3️⃣ Encode in batches to avoid memory issues
# -------------------------------
batch_size = 1000
all_embeddings = []

print("Encoding started...")
for i in tqdm(range(0, len(df), batch_size)):
    batch_texts = df["user_input"].iloc[i:i+batch_size].tolist()
    batch_emb = model.encode(batch_texts, convert_to_numpy=True)
    all_embeddings.append(batch_emb)

# Stack all batches
embeddings = np.vstack(all_embeddings)
print("Embeddings shape:", embeddings.shape)

# -------------------------------
# 4️⃣ Build FAISS index
# -------------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("Total vectors in FAISS index:", index.ntotal)

# -------------------------------
# 5️⃣ Save index + dataframe
# -------------------------------
# Ensure df matches embeddings rows
df_for_index = df.iloc[:embeddings.shape[0]]

with open("rag_store.pkl", "wb") as f:
    pickle.dump((index, df_for_index), f)

print("RAG index built and saved successfully.")
