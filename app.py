
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Vehicle Price Predictor",
    page_icon="🚗"
)

st.title("🚗 Used Vehicle Resale Price Prediction")

st.write(
    "Predict the estimated resale value "
    "of a pre-owned vehicle using Machine Learning."
)

MODEL_PATH = "vehicle_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file is missing.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter Vehicle Details")

brand = st.selectbox(
    "Vehicle Brand",
    ["Maruti", "Hyundai", "Honda", "Tata",
     "Toyota", "Kia", "Mahindra"]
)

mileage = st.number_input(
    "Mileage (KM)",
    min_value=0,
    max_value=500000,
    value=40000
)

fuel = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "CNG"]
)

year = st.number_input(
    "Manufacturing Year",
    min_value=1900,
    max_value=2026,
    value=2022
)

if st.button("Predict Resale Price"):

    vehicle = pd.DataFrame({
        "Brand": [brand],
        "Mileage": [mileage],
        "Fuel_Type": [fuel],
        "Year": [year]
    })

    prediction = model.predict(vehicle)[0]

    st.success(
        f"Estimated Resale Price: ₹{prediction:,.0f}"
    )

    st.caption(
        "Educational demonstration. "
        "Actual resale prices may vary."
    )
