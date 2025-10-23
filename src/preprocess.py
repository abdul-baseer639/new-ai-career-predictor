# src/preprocess.py
import pandas as pd
from sentence_transformers import SentenceTransformer
import joblib
import os

EMB_MODEL = 'all-MiniLM-L6-v2'  # small & quick
VECTOR_STORE_PATH = "../models/vector_store.joblib"

def build_vector_store(careers_csv="../data/careers_master.csv", out_path=VECTOR_STORE_PATH, emb_model_name=EMB_MODEL):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    careers = pd.read_csv(careers_csv)
    model = SentenceTransformer(emb_model_name)
    docs = (careers['title'].fillna('') + '. ' + careers['short_description'].fillna('') + ' Skills: ' + careers['required_skills'].fillna('')).tolist()
    embeddings = model.encode(docs, show_progress_bar=True)
    vector_store = {
        'careers_df': careers,
        'embeddings': embeddings,
        'doc_texts': docs,
        'emb_model_name': emb_model_name
    }
    joblib.dump(vector_store, out_path)
    print(f"Saved vector store to {out_path}")

if __name__ == "__main__":
    build_vector_store()
