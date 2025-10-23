# src/agent_tools.py
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

EMB_MODEL = 'all-MiniLM-L6-v2'
VECTOR_STORE_PATH = "../models/vector_store.joblib"
CLASSIFIER_PATH = "../models/classifier.joblib"

class CareerVectorSearch:
    def __init__(self, vector_store_path=VECTOR_STORE_PATH, emb_model_name=EMB_MODEL):
        if not os.path.exists(vector_store_path):
            raise FileNotFoundError(f"Vector store not found at {vector_store_path}. Run preprocess.py first.")
        vs = joblib.load(vector_store_path)
        self.careers = vs['careers_df']
        self.embeddings = vs['embeddings']
        self.doc_texts = vs['doc_texts']
        self.model = SentenceTransformer(emb_model_name)

    def query(self, text, top_k=5):
        q_emb = self.model.encode([text])
        sims = cosine_similarity(q_emb, self.embeddings)[0]
        idx = np.argsort(-sims)[:top_k]
        results = []
        for i in idx:
            results.append({
                'career_id': self.careers.iloc[i]['career_id'],
                'title': self.careers.iloc[i]['title'],
                'short_description': self.careers.iloc[i]['short_description'],
                'score': float(sims[i])
            })
        return results

def load_classifier(path=CLASSIFIER_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Classifier not found at {path}. Run train.py first.")
    return joblib.load(path)

def suggest_courses_for_career(career_id):
    mapping = {
        'AI_DS': ['Intro to Python', 'Statistics for Data Science', 'Machine Learning (Andrew Ng)'],
        'ML_ENG': ['Deep Learning Specialization', 'Software Engineering for ML', 'MLOps'],
        'SE': ['Data Structures & Algorithms', 'System Design', 'Software Engineering Practicum'],
        'UX': ['Interaction Design', 'User Research', 'Figma Bootcamp'],
        'DATA_ENG': ['SQL & Data Warehousing', 'ETL patterns', 'Big Data with Spark']
    }
    return mapping.get(career_id, ['General programming', 'Problem solving'])
