import streamlit as st
import numpy as np
import pickle
import os

MODEL_PATH = "delivery_risk_model.pkl"

st.set_page_config(page_title="Pregnancy Delivery Risk Prediction")

st.title("🤰 Pregnancy Delivery Risk Prediction System")
st.write("Predict whether delivery is **Easy** or **Critical** using maternal health data.")

# Try to load model and show helpful messages if missing or failing
model = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        st.success("Loaded trained model.")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.info("You can retrain by running `python train_model.py` in the project folder.")
else:
    st.warning("Model file not found. Run `python train_model.py` to create `delivery_risk_model.pkl`.")

st.markdown("---")

with st.form("input_form"):
    age = st.number_input("Age", min_value=10, max_value=60, value=25)
    systolic_bp = st.number_input("Systolic Blood Pressure", value=120)
    diastolic_bp = st.number_input("Diastolic Blood Pressure", value=80)
    blood_sugar = st.number_input("Blood Sugar Level", value=6.0, format="%.2f")
    body_temp = st.number_input("Body Temperature (°F)", value=98.6, format="%.1f")
    heart_rate = st.number_input("Heart Rate", value=75)

    submit = st.form_submit_button("Predict Delivery Risk")

if submit:
    if model is None:
        st.error("Model is not loaded. Run `python train_model.py` and restart the app.")
    else:
        try:
            input_data = np.array([[age, systolic_bp, diastolic_bp, blood_sugar, body_temp, heart_rate]])
            prediction = model.predict(input_data)
            if prediction[0] == 0:
                st.success("✅ Prediction: Easy Delivery (Low Risk)")
            else:
                st.error("⚠️ Prediction: Critical Delivery (High Risk)")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e)

st.markdown("---")
st.write("If the page stays blank, open your browser devtools (F12) → Console and paste any errors here.")

