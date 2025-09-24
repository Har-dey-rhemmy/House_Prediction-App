import streamlit as st
import pandas as pd
import joblib


try:
    model_pipeline = joblib.load('full_pipeline.pkl')
except FileNotFoundError:
    st.error("Error: Model file not found. Please ensure 'full_pipeline.pkl' is in the same directory.")
    st.stop()

# --- Main Streamlit App ---
st.title("🏡 House Value Predictor")
st.markdown("### Enter the housing features to get a price prediction.")
st.write(' Median income has the highest impact on the prediction.')

# Create the input forms
st.sidebar.header("House Features")

# Numerical inputs
housing_median_age = st.sidebar.slider("1. Median House Age", min_value=1, max_value=100, value=100)
total_rooms = st.sidebar.number_input("2. Total Rooms", min_value=1, value=2500)
total_bedrooms = st.sidebar.number_input("3. Total Bedrooms", min_value=1, value=500)
households = st.sidebar.number_input("4. Households", min_value=1, value=5000)
median_income = st.sidebar.number_input("5. Median Income", min_value=0.0, max_value=30.0, value=3.0, step=0.01)
ocean_proximity_less_than_1h_OCEAN = st.sidebar.number_input("6. Ocean Proximity <1H OCEAN", min_value=0, max_value=1, value=0)
ocean_proximity_near_bay = st.sidebar.number_input("6. Ocean Proximity NEAR BAY", min_value=0, max_value=1, value=0)
ocean_proximity_near_ocean = st.sidebar.number_input("6. Ocean Proximity NEAR OCEAN", min_value=0, max_value=1, value=0)

if st.sidebar.button("Predict House Value"):
    user_input_df = pd.DataFrame([[
        housing_median_age, total_rooms, total_bedrooms, households, 
        median_income, ocean_proximity_less_than_1h_OCEAN, ocean_proximity_near_bay, ocean_proximity_near_ocean
    ]], columns=['housing_median_age', 'total_rooms', 'total_bedrooms', 
                 'households', 'median_income', 'ocean_proximity_<1H OCEAN', 'ocean_proximity_NEAR BAY', 'ocean_proximity_NEAR OCEAN'])

    
    predicted_value = model_pipeline.predict(user_input_df)

# Display the prediction result
    st.header("Prediction Result:")
    st.success(f"The predicted house value is: ${predicted_value[0]:,.2f}")

    st.markdown("### Note: This was trained on historical data and may not reflect current market conditions.")
