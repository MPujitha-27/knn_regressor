import pickle
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Features and target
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
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

# Train model
model = KNeighborsRegressor(
    n_neighbors=5
)

model.fit(x_train, y_train)

# Save model
with open("../models/knn_regressor.pkl", "wb") as f:
    pickle.dump(model, f)

# Save scaler
with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model saved successfully")