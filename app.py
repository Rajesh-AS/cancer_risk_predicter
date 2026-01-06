import pandas as pd

if st.button("🔍 Predict"):
    input_data = pd.DataFrame([[
        age,
        gender,
        bmi,
        smoking,
        genetic_risk,
        physical_activity,
        alcohol_intake,
        cancer_history
    ]], columns=model.feature_names_in_)

    proba = model.predict_proba(input_data)[0][1]

    st.write(f"📊 Cancer Risk Probability: {proba * 100:.2f}%")

    if proba >= 0.6:
        st.warning("⚠️ High Cancer Risk")
    elif proba >= 0.4:
        st.info("⚠️ Moderate Cancer Risk")
    else:
        st.success("✅ Low Cancer Risk")
