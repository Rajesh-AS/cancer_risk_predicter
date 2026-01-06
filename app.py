import streamlit as st
import joblib
import numpy as np
import os

# ----------------------------------
# Page configuration
# ----------------------------------
st.set_page_config(page_title="Cancer Risk Prediction", page_icon="🩺")

st.title("🩺 Cancer Risk Prediction using Random Forest")
st.write("Enter patient details to predict **Cancer Risk Level**")

# ----------------------------------
# Load model safely
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cancer_model.pkl")
model = joblib.load(MODEL_PATH)

st.subheader("🔢 Input Features")

# ----------------------------------
# User Inputs (Human-friendly)
# ----------------------------------
age = st.number_input("Age", min_value=0, max_value=120, value=30)

gender_label = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender_label == "Male" else 0

bmi = st.number_input("BMI", min_value=0.0, value=22.0)

smoking_label = st.selectbox("Smoking Habit", ["No", "Yes"])
smoking = 1 if smoking_label == "Yes" else 0

genetic_label = st.selectbox("Genetic Risk", ["No", "Yes"])
genetic_risk = 1 if genetic_label == "Yes" else 0

physical_activity = st.number_input(
    "Physical Activity (hours/week)", min_value=0.0, value=3.0
)

alcohol_label = st.selectbox("Alcohol Intake", ["No", "Yes"])
alcohol_intake = 1 if alcohol_label == "Yes" else 0

history_label = st.selectbox("Family Cancer History", ["No", "Yes"])
cancer_history = 1 if history_label == "Yes" else 0

# ----------------------------------
# Prediction (FINAL FIX)
# ----------------------------------
if st.button("🔍 Predict"):
    # CREATE input_data INSIDE the button block
    input_data = np.array([[
        age,
        gender,
        bmi,
        smoking,
        genetic_risk,
        physical_activity,
        alcohol_intake,
        cancer_history
    ]])

    # Probability-based prediction
    proba = model.predict_proba(input_data)[0][1]

    st.write(f"📊 Cancer Risk Probability: {proba * 100:.2f}%")

    if proba >= 0.6:
        st.warning("⚠️ High Cancer Risk Detected")
    elif proba >= 0.4:
        st.info("⚠️ Moderate Cancer Risk")
    else:
        st.success("✅ Low Cancer Risk")
