import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Cancer Risk Prediction", page_icon="🧬")

st.title("🧬 Cancer Risk Prediction System")
st.write("Predict cancer risk using a Random Forest ML model")

# Load model safely
MODEL_PATH = os.path.join("models", "cancer_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# User Inputs
age = st.slider("Age", 18, 90, 40)
gender = st.selectbox("Gender (0 = Female, 1 = Male)", [0, 1])
bmi = st.slider("BMI", 10.0, 45.0, 22.0)
smoking = st.selectbox("Smoking (0 = No, 1 = Yes)", [0, 1])
genetic_risk = st.selectbox("Genetic Risk (0 = No, 1 = Yes)", [0, 1])
physical_activity = st.slider("Physical Activity Level (1–10)", 1, 10, 5)
alcohol_intake = st.slider("Alcohol Intake Level (1–10)", 1, 10, 3)
cancer_history = st.selectbox("Family Cancer History (0 = No, 1 = Yes)", [0, 1])

if st.button("🔍 Predict"):
    input_data = pd.DataFrame([[
        age, gender, bmi, smoking, genetic_risk,
        physical_activity, alcohol_intake, cancer_history
    ]], columns=model.feature_names_in_)

    proba = model.predict_proba(input_data)[0][1]

    st.subheader(f"📊 Cancer Risk Probability: {proba * 100:.2f}%")

    if proba >= 0.6:
        st.error("⚠️ High Cancer Risk")
    elif proba >= 0.4:
        st.warning("⚠️ Moderate Cancer Risk")
    else:
        st.success("✅ Low Cancer Risk")
