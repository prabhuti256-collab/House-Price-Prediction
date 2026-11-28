
# House Price Prediction - Advanced Linear Regression

import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load Dataset
data = pd.read_csv("dataset/house_prices.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower()

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)
print("\nAvailable Columns:", data.columns.tolist())

# Step 2: Select Required Features
required_columns = ["area", "bedrooms", "bathrooms", "price"]

for col in required_columns:
    if col not in data.columns:
        raise ValueError(f"Required column missing: {col}")

data = data[required_columns].copy()

# Step 3: Data Cleaning
data = data.dropna()

for col in required_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna()
data = data[(data > 0).all(axis=1)]

print("\nCleaned Dataset Shape:", data.shape)

# Step 4: Select Features and Target
X = data[["area", "bedrooms", "bathrooms"]]
y = data["price"]

# Step 5: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 6: Create and Train Model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 7: Make Predictions
y_pred = model.predict(X_test)

# Step 8: Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Step 9: Save Evaluation Metrics
metrics = {
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2 Score": float(r2),
    "Training Records": int(len(X_train)),
    "Testing Records": int(len(X_test))
}

with open("model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# Step 10: Save Actual vs Predicted Results
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

results.to_csv("prediction_results.csv", index=False)

# Step 11: Actual vs Predicted Graph
plt.figure(figsize=(9, 6))

plt.scatter(y_test, y_pred, alpha=0.7)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

# Step 12: Residual Plot
residuals = y_test - y_pred

plt.figure(figsize=(9, 6))

plt.scatter(y_pred, residuals, alpha=0.7)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Prices")
plt.ylabel("Prediction Errors")
plt.title("Residual Error Analysis")
plt.tight_layout()
plt.savefig("residual_plot.png")
plt.close()

# Step 13: Feature Coefficient Graph
coefficients = pd.Series(
    model.coef_,
    index=X.columns
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=coefficients.values,
    y=coefficients.index
)

plt.xlabel("Regression Coefficient")
plt.ylabel("House Features")
plt.title("Linear Regression Feature Coefficients")
plt.tight_layout()
plt.savefig("feature_coefficients.png")
plt.close()

# Step 14: Save Trained Model
joblib.dump(model, "house_price_model.pkl")

print("\nAll Files Saved Successfully!")
print("1. house_price_model.pkl")
print("2. model_metrics.json")
print("3. prediction_results.csv")
print("4. actual_vs_predicted.png")
print("5. residual_plot.png")
print("6. feature_coefficients.png")

