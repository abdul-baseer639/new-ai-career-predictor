# src/agent.py
from agent_tools import CareerVectorSearch, load_classifier, suggest_courses_for_career
import pandas as pd

class CareerAgent:
    def __init__(self, vector_store_path="../models/vector_store.joblib", classifier_path="../models/classifier.joblib"):
        # Initialize vector search and classifier
        self.search = CareerVectorSearch(vector_store_path)
        self.clf = load_classifier(classifier_path)

    def predict_from_profile(self, profile_dict, top_k=3):
        # Prepare structured input
        structured_input = {
            'education_level': profile_dict.get('education_level','Bachelors'),
            'skills': profile_dict.get('skills',''),
            'interests': profile_dict.get('interests',''),
            'aptitude_q1': profile_dict.get('aptitude_q1',5),
            'aptitude_q2': profile_dict.get('aptitude_q2',5),
            'aptitude_q3': profile_dict.get('aptitude_q3',5),
            'aptitude_q4': profile_dict.get('aptitude_q4',5),
            'aptitude_q5': profile_dict.get('aptitude_q5',5),
        }
        X_df = pd.DataFrame([structured_input])
        proba = {}
        try:
            probs = self.clf.predict_proba(X_df)
            classes = self.clf.classes_
            proba = dict(zip(classes, probs[0]))
        except Exception:
            # fallback if classifier doesn't support predict_proba
            pred = self.clf.predict(X_df)[0]
            proba = {pred: 1.0}

        # Semantic search
        text_query = profile_dict.get('skills','') + ' ' + profile_dict.get('interests','')
        sem_results = self.search.query(text_query, top_k=top_k)

        # Combine scores (weighted)
        combined = {}
        sem_scores = {r['career_id']: r['score'] for r in sem_results}
        max_sem = max(sem_scores.values()) if sem_scores else 1.0
        for cid, s in sem_scores.items():
            sem_norm = (s / max_sem) if max_sem != 0 else s
            clf_p = proba.get(cid, 0.0)
            combined_score = 0.6 * sem_norm + 0.4 * clf_p
            combined[cid] = combined_score

        # add classifier-only predictions
        for cid, p in proba.items():
            if cid not in combined:
                combined[cid] = 0.4 * p

        sorted_cids = sorted(combined.items(), key=lambda x: -x[1])[:top_k]
        out = []
        for cid, score in sorted_cids:
            # get title from careers df
            career_row = self.search.careers[self.search.careers['career_id'] == cid]
            if not career_row.empty:
                title = career_row.iloc[0]['title']
            else:
                # if not found, fallback to sem results
                title = next((r['title'] for r in sem_results if r['career_id'] == cid), cid)
            out.append({
                'career_id': cid,
                'title': title,
                'score': float(score),
                'suggested_courses': suggest_courses_for_career(cid)
            })

        return {
            'predictions': out,
            'classifier_raw': proba,
            'semantic_results': sem_results
        }

    def chat_response(self, user_message, profile_context=None):
        if profile_context:
            preds = self.predict_from_profile(profile_context, top_k=3)
            reply = {
                'text': f"Based on your profile I recommend these careers (top {len(preds['predictions'])}):",
                'predictions': preds['predictions']
            }
            return reply
        else:
            sem = self.search.query(user_message, top_k=3)
            return {'text': 'Here are careers related to your message', 'predictions': sem}
