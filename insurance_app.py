
import streamlit as st
import pandas as pd
import joblib
import os

# Configure the application
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🏥",
    layout="centered"
)

# Locate the project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and feature names
model = joblib.load(
    os.path.join(BASE_DIR, "insurance_model.pkl")
)

feature_names = joblib.load(
    os.path.join(BASE_DIR, "insurance_features.pkl")
)

# Application heading
st.title("🏥 Medical Insurance Cost Prediction")

st.write(
    "Enter your details below to estimate your medical insurance charges."
)

st.divider()

# Customer information
st.header("Customer Information")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=64,
    value=30
)

sex = st.selectbox(
    "Sex",
    ["Female", "Male"]
)

bmi = st.number_input(
    "Body Mass Index (BMI)",
    min_value=15.0,
    max_value=55.0,
    value=25.0,
    step=0.1
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=5,
    value=0
)

smoker = st.selectbox(
    "Smoking Status",
    ["No", "Yes"]
)

region = st.selectbox(
    "Residential Region",
    ["Northeast", "Northwest", "Southeast", "Southwest"]
)

st.divider()

# Make prediction
if st.button("Predict Insurance Cost", use_container_width=True):

    input_data = {
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex_male": 1 if sex == "Male" else 0,
        "smoker_yes": 1 if smoker == "Yes" else 0,
        "region_northwest": 1 if region == "Northwest" else 0,
        "region_southeast": 1 if region == "Southeast" else 0,
        "region_southwest": 1 if region == "Southwest" else 0
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]

    st.success("Prediction completed!")

    st.subheader("Estimated Medical Insurance Charges")

    st.metric(
        "Predicted Insurance Cost",
        f"${prediction:,.2f}"
    )

    st.caption(
        "This is a machine learning estimate, "
        "not an actual insurance quotation."
    )
