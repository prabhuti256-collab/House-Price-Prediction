
import streamlit as st
import pandas as pd
import joblib
import json
import os

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- LOAD MODEL AND DATA ----------------
@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

@st.cache_data
def load_metrics():
    with open("model_metrics.json", "r") as file:
        return json.load(file)

@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/house_prices.csv")

try:
    model = load_model()
    metrics = load_metrics()
    dataset = load_dataset()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.info("Run `py -3.12 train_model.py` first.")
    st.stop()

# ---------------- HEADER ----------------
st.title("🏠 House Price Prediction System")
st.write(
    "Predict house prices using Machine Learning "
    "based on area, bedrooms and bathrooms."
)

st.caption("Machine Learning Model: Linear Regression | Currency: Bangladeshi Taka (৳)")

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.header("🏡 Enter House Details")

area = st.sidebar.number_input(
    "Area (Square Feet)",
    min_value=100,
    max_value=20000,
    value=1500,
    step=100
)

bedrooms = st.sidebar.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=20,
    value=3,
    step=1
)

bathrooms = st.sidebar.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2,
    step=1
)

predict_button = st.sidebar.button(
    "Predict House Price",
    type="primary",
    use_container_width=True
)

# ---------------- MODEL PERFORMANCE ----------------
st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "R² Score",
    f"{metrics['R2 Score']:.3f}"
)

col2.metric(
    "Mean Absolute Error",
    f"৳{metrics['MAE']:,.0f}"
)

col3.metric(
    "Root Mean Squared Error",
    f"৳{metrics['RMSE']:,.0f}"
)

col4.metric(
    "Training Records",
    f"{metrics['Training Records']:,}"
)

st.divider()

# ---------------- PREDICTION ----------------
st.subheader("💰 House Price Prediction")

if predict_button:
    input_data = pd.DataFrame(
        [[area, bedrooms, bathrooms]],
        columns=["area", "bedrooms", "bathrooms"]
    )

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        "Estimated House Price",
        f"৳{prediction:,.0f}"
    )

    st.write(
        f"For a house with **{area:,} sq. ft.**, "
        f"**{bedrooms} bedrooms** and "
        f"**{bathrooms} bathrooms**."
    )
else:
    st.info("Enter the house details in the sidebar and click Predict House Price.")

st.divider()

# ---------------- VISUALIZATIONS ----------------
st.subheader("📈 Model Visualizations")

tab1, tab2, tab3 = st.tabs([
    "Actual vs Predicted",
    "Residual Analysis",
    "Feature Importance"
])

with tab1:
    if os.path.exists("actual_vs_predicted.png"):
        st.image(
            "actual_vs_predicted.png",
            caption="Actual Prices vs Predicted Prices"
        )
    else:
        st.warning("Actual vs Predicted graph not found.")

with tab2:
    if os.path.exists("residual_plot.png"):
        st.image(
            "residual_plot.png",
            caption="Residual Error Analysis"
        )
    else:
        st.warning("Residual plot not found.")

with tab3:
    if os.path.exists("feature_coefficients.png"):
        st.image(
            "feature_coefficients.png",
            caption="Linear Regression Feature Coefficients"
        )
    else:
        st.warning("Feature coefficient graph not found.")

st.divider()

# ---------------- DATASET PREVIEW ----------------
st.subheader("📁 Housing Dataset Preview")

st.write("Explore the dataset used to train the prediction model.")

st.write("Dataset Shape:", dataset.shape)

st.dataframe(
    dataset.head(10),
    use_container_width=True
)

# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "House Price Prediction Project | Developed using Python, "
    "Pandas, Scikit-learn and Streamlit"
)

