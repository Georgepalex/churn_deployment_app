import streamlit as st
import pickle
import numpy as np

#Load scaler
scaler = pickle.load(open("model/scaler.pkl", "rb"))

# Load model
model = pickle.load(open("model/churn_model.pkl", "rb"))

st.title("Customer Churn Prediction")

st.write("Enter customer details")

# Numerical inputs
age = st.number_input("Age", 18, 100)
subscription = st.number_input("Subscription Length (Months)", 0, 60)
monthly_bill = st.number_input("Monthly Bill")
usage = st.number_input("Total Usage (GB)")

# Gender
gender = st.selectbox("Gender", ["Male", "Female"])
gender_male = 1 if gender == "Male" else 0

# Location (ONE selection → convert to multiple columns)
location = st.selectbox(
    "Location",
    ["Houston", "Los Angeles", "Miami", "New York"]
)

# One-hot encoding for location
loc_houston = 1 if location == "Houston" else 0
loc_la = 1 if location == "Los Angeles" else 0
loc_miami = 1 if location == "Miami" else 0
loc_ny = 1 if location == "New York" else 0

# Prediction
if st.button("Predict"):

    features = np.array([[
        age,
        subscription,
        monthly_bill,
        usage,
        gender_male,
        loc_houston,
        loc_la,
        loc_miami,
        loc_ny
    ]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer likely to stay")