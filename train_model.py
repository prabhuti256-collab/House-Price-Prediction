
# House Price Prediction using Linear Regression

# Import required libraries
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Step 1: Load Dataset
data = pd.read_csv("dataset/house_prices.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# Step 2: Select Input and Output Variables
X = data[["Square_Feet", "Bedrooms", "Bathrooms"]]
y = data["Price"]

# Step 3: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create Linear Regression Model
model = LinearRegression()

# Step 5: Train the Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 6: Predict House Prices
y_pred = model.predict(X_test)

# Step 7: Evaluate Model Performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Step 8: Display Model Coefficients
print("\nModel Coefficients")
print("------------------")
print("Intercept:", model.intercept_)
print("Square Feet:", model.coef_[0])
print("Bedrooms:", model.coef_[1])
print("Bathrooms:", model.coef_[2])

# Step 9: Save Trained Model
joblib.dump(model, "house_price_model.pkl")

print("\nTrained Model Saved Successfully!")

