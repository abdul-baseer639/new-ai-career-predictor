# AI Career Predictor (Agent)

## Overview
This project is a local AI "agent" that predicts career fits based on a user profile using:
- semantic search (sentence-transformers embeddings)
- a lightweight classifier (RandomForest) trained on synthetic profiles
- a Streamlit UI for interaction

## Setup
1. Create project folders:
   - `mkdir -p ai-career-predictor/src ai-career-predictor/data ai-career-predictor/models`
   - Place the `src` files into `ai-career-predictor/src`

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
