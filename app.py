import streamlit as st, sys, os
st.set_page_config(layout="wide")
st.sidebar.write("✅ App booted")
st.sidebar.write(f"Python: {sys.version.split()[0]}")
st.sidebar.write(f"Working dir: {os.getcwd()}")

import streamlit as st
import pandas as pd
import joblib
from utils import preprocess_input

st.title("🏡 Real Estate Price Estimator yee")
st.write("Estimate house prices using a trained ML model.")

# Load trained model
model = joblib.load("models/house_price_model.pkl")

# Input fields
sqft = st.number_input("Square Footage", min_value=500, max_value=10000, step=50)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, step=1)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)
location = st.selectbox("Location", ["Downtown", "Suburb", "Rural"])

if st.button("Predict Price"):
    input_data = pd.DataFrame([{
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location": location
    }])
    
    processed = preprocess_input(input_data)
    prediction = model.predict(processed)[0]
    st.success(f"Estimated Price: ${prediction:,.2f}")
