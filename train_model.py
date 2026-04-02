import streamlit as st
import numpy as np
import pickle

# Load trained model
with open("delivery_risk_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Pregnancy Delivery Risk Prediction")

st.title("🤰 Pregnancy Delivery Risk Prediction System")
st.write("Predict whether delivery is **Easy** or **Critical** using maternal health data.")

# User inputs
age = st.number_input("Age", min_value=10, max_value=60, value=25)
systolic_bp = st.number_input("Systolic Blood Pressure", value=120)
diastolic_bp = st.number_input("Diastolic Blood Pressure", value=80)
blood_sugar = st.number_input("Blood Sugar Level", value=6.0)
body_temp = st.number_input("Body Temperature (°F)", value=98.6)
heart_rate = st.number_input("Heart Rate", value=75)

if st.button("Predict Delivery Risk"):
    input_data = np.array([[age, systolic_bp, diastolic_bp,
                             blood_sugar, body_temp, heart_rate]])

    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("✅ Prediction: Easy Delivery (Low Risk)")
    else:
        st.error("⚠️ Prediction: Critical Delivery (High Risk)")
