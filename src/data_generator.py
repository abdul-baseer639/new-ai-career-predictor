# src/data_generator.py
import random
import pandas as pd
import os

CAREERS = [
    {"career_id": "AI_DS", "title": "Data Scientist", "short_description": "Analyze data, build statistical and ML models.", "required_skills": "python,statistics,ml,data-visualization", "typical_degree": "Bachelors"},
    {"career_id": "ML_ENG", "title": "Machine Learning Engineer", "short_description": "Productionize ML systems and deploy models.", "required_skills": "python,ml,software-engineering,devops", "typical_degree": "Bachelors"},
    {"career_id": "SE", "title": "Software Engineer", "short_description": "Design, build and maintain software systems.", "required_skills": "programming,data-structures,algorithms,system-design", "typical_degree": "Bachelors"},
    {"career_id": "UX", "title": "UX Designer", "short_description": "Design user interfaces and conduct user research.", "required_skills": "ui-design,prototyping,research,visual-design", "typical_degree": "Bachelors"},
    {"career_id": "DATA_ENG", "title": "Data Engineer", "short_description": "Build reliable data pipelines and warehouses.", "required_skills": "sql,etl,python,big-data", "typical_degree": "Bachelors"}
]

SKILL_POOL = ["python", "sql", "excel", "git", "linux", "java", "c++", "statistics", "ml", "data-visualization", "etl", "spark", "docker", "kubernetes", "figma"]

def generate_profiles(n=800, out_dir="../data"):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i in range(n):
        education = random.choice(["HighSchool","Diploma","Bachelors","Masters","PhD"])
        career = random.choice(CAREERS)
        career_skills = career["required_skills"].split(",")
        # ensure some overlap
        skills = list(set(random.sample(career_skills, k=max(1, len(career_skills)//2))
                          + random.sample(SKILL_POOL, k=2)))
        interests = random.choice([
            "building ML models", "web development", "user experience design",
            "data engineering and pipelines", "data visualization and storytelling"
        ]) + "."
        aptitude = {f"aptitude_q{j+1}": round(random.uniform(3,10), 2) for j in range(5)}
        rows.append({
            "profile_id": f"P{i}",
            "name": f"User{i}",
            "education_level": education,
            "skills": ",".join(skills),
            "interests": interests,
            **aptitude,
            "target_career_id": career["career_id"]
        })
    df = pd.DataFrame(rows)
    careers_df = pd.DataFrame(CAREERS)
    df.to_csv(os.path.join(out_dir, "synthetic_profiles.csv"), index=False)
    careers_df.to_csv(os.path.join(out_dir, "careers_master.csv"), index=False)
    print(f"Generated {n} profiles in {out_dir}")

if __name__ == "__main__":
    generate_profiles(800, out_dir="../data")
