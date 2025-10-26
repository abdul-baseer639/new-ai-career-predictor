# src/app_streamlit.py
import streamlit as st
from agent import CareerAgent

st.set_page_config(page_title='AI Career Predictor', layout='centered')

# Cache the agent (keeps model loaded)
@st.cache_resource
def load_agent():
    return CareerAgent()

agent = load_agent()

# ---- Streamlit UI ---- #
st.title('🎯 AI Career Predictor')
st.write('Welcome! This AI agent predicts the best career paths based on your profile.')

# ---- Profile Form ---- #
with st.form('profile_form'):
    st.header('🧠 Your Profile')
    name = st.text_input('Full Name')
    education = st.selectbox('Highest Education Level', ['HighSchool', 'Diploma', 'Bachelors', 'Masters', 'PhD'])
    skills = st.text_area('List your skills (comma-separated)', value='python, sql, data analysis')
    interests = st.text_area('What are your interests?', value='I like solving problems and working with data.')

    st.subheader('📊 Aptitude Scores (0–10)')
    a1 = st.slider('Problem Solving', 0, 10, 7)
    a2 = st.slider('Mathematical Ability', 0, 10, 6)
    a3 = st.slider('Programming Logic', 0, 10, 7)
    a4 = st.slider('Creativity', 0, 10, 5)
    a5 = st.slider('Communication', 0, 10, 6)

    submitted = st.form_submit_button('🚀 Predict Careers')

# ---- Handle Form Submission ---- #
if submitted:
    profile = {
        'education_level': education,
        'skills': skills,
        'interests': interests,
        'aptitude_q1': a1,
        'aptitude_q2': a2,
        'aptitude_q3': a3,
        'aptitude_q4': a4,
        'aptitude_q5': a5,
    }

    with st.spinner('🔍 Analyzing your profile...'):
        # Use original CareerAgent prediction logic
        result = agent.predict_from_profile(profile, top_k=5)

    st.success('✅ Prediction complete!')

    # ---- Display Results ---- #
    st.markdown('---')
    st.subheader('🏆 Top Career Matches')

    for p in result['predictions']:
        st.markdown(f"### 🎓 {p['title']} — Score: **{p['score']:.2f}**")
        st.write('**Recommended Courses:**')
        for c in p['suggested_courses']:
            st.write(f"- {c}")

    st.markdown('---')
    st.write('📈 **Classifier Confidence (Top 5)**')
    for k, v in sorted(result['classifier_raw'].items(), key=lambda x: -x[1])[:5]:
        st.write(f"- {k}: {v:.2f}")
