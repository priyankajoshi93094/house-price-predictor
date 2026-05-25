import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open("house_price_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Exchange rate (USD to INR)
usd_to_inr = 83  

# Streamlit UI
st.title("🏡 House Pricing detection system")

# Input fields for multiple features
sqft = st.number_input("Enter Square Footage:", min_value=100, step=10, value=1000)
bedrooms = st.number_input("Number of Bedrooms:", min_value=1, step=1, value=3)
bathrooms = st.number_input("Number of Bathrooms:", min_value=1, step=1, value=1)
floors = st.number_input("Number of Floors:", min_value=1, step=1, value=1)

# Dropdown for location type
location_type = st.selectbox("Location Type:", ["Urban", "Suburban", "Rural"])

# Encoding location type into numbers
location_mapping = {"Urban": 2, "Suburban": 1, "Rural": 0}
location_encoded = location_mapping[location_type]

# Predict button
if st.button("Predict Price"):
    try:
        # Creating feature array
        features = np.array([[sqft, bedrooms, bathrooms, floors, location_encoded]])

        # Model prediction
        prediction_usd = max(0, model.predict(features)[0])  # Avoid negative price
        prediction_inr = prediction_usd * usd_to_inr

        st.success(f"Estimated House Price: **${prediction_usd:,.2f}** (USD)")
        st.success(f"Estimated House Price: **₹{prediction_inr:,.2f}** (INR)")

    except Exception as e:
        st.error(f"⚠️ An error occurred: {str(e)}")
