
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("house_price_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Main heading
st.title("🏠 House Price Prediction System")

st.write(
    "Predict house prices using Machine Learning "
    "based on square footage, bedrooms and bathrooms."
)

st.divider()

# Input section
st.subheader("Enter House Details")

area = st.number_input(
    "Square Footage",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

# Prediction button
if st.button("Predict House Price", use_container_width=True):

    house = pd.DataFrame(
        [[area, bedrooms, bathrooms]],
        columns=[
            "Square_Feet",
            "Bedrooms",
            "Bathrooms"
        ]
    )

    prediction = model.predict(house)[0]

    st.success("Prediction Completed Successfully!")

    st.metric(
        label="Estimated House Price",
        value=f"${prediction:,.2f}"
    )

    st.info(
        "This price is an estimate based on the "
        "trained dataset."
    )

# Footer
st.divider()

st.caption(
    "Developed using Python, Streamlit and Linear Regression"
)

