# src/train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
import joblib
import os

CLASSIFIER_PATH = "../models/classifier.joblib"

def train_classifier(profiles_csv="../data/synthetic_profiles.csv", out_model=CLASSIFIER_PATH):
    os.makedirs(os.path.dirname(out_model), exist_ok=True)
    df = pd.read_csv(profiles_csv)
    # features: education_level, skills (text), interests (text), aptitude scores
    X = df[["education_level","skills","interests","aptitude_q1","aptitude_q2","aptitude_q3","aptitude_q4","aptitude_q5"]]
    y = df['target_career_id']

    text_transform = TfidfVectorizer(ngram_range=(1,2), max_features=3000)
    preproc = ColumnTransformer([
        ("edu", OneHotEncoder(handle_unknown='ignore'), [0]),
        ("skills_tfidf", text_transform, 1),
        ("interests_tfidf", text_transform, 2),
    ], remainder='passthrough')

    clf = Pipeline([
        ("preproc", preproc),
        ("rf", RandomForestClassifier(n_estimators=150, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    clf.fit(X_train, y_train)
    print("Train score:", clf.score(X_train, y_train))
    print("Test score:", clf.score(X_test, y_test))
    joblib.dump(clf, out_model)
    print(f"Saved classifier to {out_model}")

if __name__ == "__main__":
    train_classifier()
