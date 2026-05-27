import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Load model
with open("models/knn_regressor.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Features
x = df.drop("Price", axis=1)
y = df["Price"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Scale
x_test_scaled = scaler.transform(x_test)

# Predict
y_pred = model.predict(x_test_scaled)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Page config
st.set_page_config(
    page_title="KNN House Price Prediction",
    layout="centered"
)

# Title
st.title("KNN Regressor - House Price Prediction")
st.write("Predict California house prices.")

# Metrics
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.3f}")
c2.metric("RMSE", f"{rmse:.3f}")

c3, c4 = st.columns(2)
c3.metric("R² Score", f"{r2:.3f}")
c4.metric("K Value", "5")

# Actual vs Predicted Plot
st.subheader("Actual vs Predicted")

fig, ax = plt.subplots()

ax.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")

st.pyplot(fig)

# Residual Plot
st.subheader("Residual Plot")

residuals = y_test - y_pred

fig2, ax2 = plt.subplots()

ax2.scatter(
    y_pred,
    residuals,
    alpha=0.5
)

ax2.axhline(y=0)

ax2.set_xlabel("Predicted Price")
ax2.set_ylabel("Residual Error")

st.pyplot(fig2)

# Inputs
st.subheader("Enter House Details")

MedInc = st.slider("Median Income", 0.0, 15.0, 5.0)
HouseAge = st.slider("House Age", 1.0, 52.0, 20.0)
AveRooms = st.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.slider("Population", 1.0, 40000.0, 1000.0)
AveOccup = st.slider("Average Occupancy", 1.0, 20.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 35.0)
Longitude = st.slider("Longitude", -125.0, -114.0, -120.0)

if st.button("Predict"):

    input_data = pd.DataFrame([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]], columns=x.columns)

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    st.success(f"Predicted House Price: ${prediction:.3f} lakh")