# Linear Regression for Predicting Room Cleaning Time

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- DATASET ----------------
# Features:
# Room_Size (sq.m), Dirt_Level (1-10), Obstacles, Robot_Speed (m/s)
# Target:
# Cleaning_Time (minutes)

data = {
    'Room_Size': [20, 35, 50, 45, 60, 30, 25, 55, 40, 70],
    'Dirt_Level': [3, 7, 5, 6, 8, 4, 2, 9, 6, 10],
    'Obstacles': [2, 5, 3, 4, 6, 2, 1, 5, 3, 7],
    'Robot_Speed': [1.5, 1.2, 1.8, 1.6, 1.1, 1.7, 2.0, 1.3, 1.5, 1.0],
    'Cleaning_Time': [15, 30, 28, 27, 40, 18, 12, 38, 25, 45]
}

df = pd.DataFrame(data)

# ---------------- PREPROCESSING ----------------
X = df[['Room_Size', 'Dirt_Level', 'Obstacles', 'Robot_Speed']]
y = df['Cleaning_Time']

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- MODEL TRAINING ----------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)

# ---------------- EVALUATION ----------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

print("\nPredicted Cleaning Times:", y_pred)
print("Actual Cleaning Times:", list(y_test))

print("\nMean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# ---------------- USER INPUT PREDICTION ----------------
print("\n--- Predict Cleaning Time for New Room ---")
room_size = float(input("Enter Room Size: "))
dirt_level = float(input("Enter Dirt Level (1-10): "))
obstacles = int(input("Enter Number of Obstacles: "))
robot_speed = float(input("Enter Robot Speed: "))

new_data = [[room_size, dirt_level, obstacles, robot_speed]]
predicted_time = model.predict(new_data)

print("Estimated Cleaning Time:", round(predicted_time[0], 2), "minutes")