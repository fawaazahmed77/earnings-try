import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Earnings Manipulation Predictor")

st.title("Earnings Manipulation Prediction")

# Debug: check files
st.write("Files in directory:", os.listdir())

# Load trained model
model = joblib.load("model.pkl")

st.subheader("Enter Input Values")

# Automatically create inputs based on trained features
feature_names = model.feature_names_in_
inputs = []

for feature in feature_names:
    value = st.number_input(f"{feature}")
    inputs.append(value)

if st.button("Predict"):
    input_df = pd.DataFrame([inputs], columns=feature_names)
    prediction = model.predict(input_df)
    st.success(f"Prediction Output: {prediction[0]}")
