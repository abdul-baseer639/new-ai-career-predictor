# src/app_streamlit.py
import streamlit as st
from agent import CareerAgent
import ollama  # Corrected import

st.set_page_config(page_title='AI Career Predictor', layout='centered')

# Cache the agent to avoid reloading models every run
@st.cache_resource
def load_agent():
    return CareerAgent()

agent = load_agent()

# Function to get Ollama explanation
@st.cache_data
def explain_with_ollama(profile, predictions):
    prompt = f"""
You are a career advisor. 
The user has the following profile:
{profile}

Top predicted careers:
{predictions}

Explain why these careers fit this user and suggest 2-3 beginner-friendly courses for each career.
Provide your response as a friendly advice for the user.
"""
    # Specify the model here
    response = ollama.chat(prompt, model="phi3")
    return response


# ---- Streamlit UI ---- #
st.title('🎯 AI Career Predictor — Agent Mode with Ollama')
st.write('Welcome! This AI agent predicts the best career paths based on your profile and explains them in natural language.')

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
        # Original prediction logic remains intact
        result = agent.predict_from_profile(profile, top_k=5)

    st.success('✅ Prediction complete!')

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

    st.markdown('---')
    st.subheader('💬 Ollama Explanation')
    with st.spinner('💡 Generating natural language explanation...'):
        ollama_reply = explain_with_ollama(profile, result['predictions'])
        st.info(ollama_reply)

# ---- Chat Interface ---- #
st.markdown('---')
st.header('💬 Ask CareerBot')
user_q = st.text_input('Ask me anything about careers, skills, or learning paths:')

if st.button('Ask CareerBot') and user_q:
    try:
        # Cache repeated queries for speed
        @st.cache_data
        def query_with_ollama(text, profile_context=None):
            # Step 1: Get original agent response
            agent_reply = agent.chat_response(text, profile_context=profile_context)

            # Step 2: Prepare prompt for Ollama reasoning
            prompt = f"""
You are CareerBot, a friendly AI career advisor.
User asked: "{text}"
User profile: {profile_context if profile_context else "No profile provided"}
Agent reply: {agent_reply['text']}
Top predicted careers (if available): {agent_reply.get('predictions', [])}

Provide a concise, friendly, and helpful explanation. Suggest additional advice, skills, or courses if relevant.
"""
            # Step 3: Call Ollama with specified model
            ollama_response = ollama.chat(prompt, model="phi3")
            
            # Step 4: Return combined response
            return {
                'agent_text': agent_reply['text'],
                'ollama_text': ollama_response,
                'predictions': agent_reply.get('predictions', [])
            }

        # Get response
        reply = query_with_ollama(user_q, profile_context=profile if 'profile' in locals() else None)

        # Display outputs
        st.subheader("🤖 Agent Response")
        st.info(reply['agent_text'])

        st.subheader("💡 Ollama Advice")
        st.info(reply['ollama_text'])

        if reply['predictions']:
            st.subheader("🏆 Top Career Predictions")
            for p in reply['predictions']:
                st.write(f"- {p.get('title', p.get('career_id'))} (score {p.get('score', 0):.2f})")

    except Exception as e:
        st.error(f'⚠️ Error: {str(e)}')

