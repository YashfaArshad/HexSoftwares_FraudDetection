import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💳 Fraud Detection System")
st.write("Enter transaction details:")

features = []

# ✅ Time (MUST BE FIRST)
time = st.number_input("Time", value=0.0)
features.append(time)

# ✅ V1 → V28
for i in range(1, 29):
    val = st.number_input(f"Feature V{i}", value=0.0)
    features.append(val)

# ✅ Amount
amount = st.number_input("Transaction Amount", value=0.0)
features.append(amount)

if st.button("Predict"):
    data = np.array(features).reshape(1, -1)
    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")