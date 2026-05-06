import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset
data = pd.read_csv("data/salary_data.csv")

# Encode categorical variables
data = pd.get_dummies(data, columns=['Education','JobRole','Location'], drop_first=True)

# Features & target
X = data.drop('Salary', axis=1)
y = data['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Multiple Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/regression_model.pkl")

# Predictions
y_pred = model.predict(X_test)

# Streamlit UI
st.title("💼 Advanced Salary Prediction (Multiple Regression)")

# Sidebar inputs
exp = st.sidebar.slider("Experience (years)", 0, 20, 5)
age = st.sidebar.slider("Age", 20, 60, 30)
edu = st.sidebar.selectbox("Education", ["Bachelor","Master","PhD"])
role = st.sidebar.selectbox("Job Role", ["Developer","Manager","Analyst"])
loc = st.sidebar.selectbox("Location", ["India","US","UK"])

# Prepare input row
user_input = pd.DataFrame([[exp, age, edu, role, loc]], 
                          columns=['Experience','Age','Education','JobRole','Location'])
user_input = pd.get_dummies(user_input, columns=['Education','JobRole','Location'])
user_input = user_input.reindex(columns=X.columns, fill_value=0)

# Prediction
st.subheader("Predicted Salary")
st.write(f"₹ {model.predict(user_input)[0]:,.2f}")

# Metrics
st.subheader("Model Performance")
st.write("R² Score:", r2_score(y_test, y_pred))
st.write("MAE:", mean_absolute_error(y_test, y_pred))
st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))  # ✅ Fixed RMSE

# Visualization
st.subheader("Actual vs Predicted Salaries")
fig, ax = plt.subplots(figsize=(8,6))

# Sort values for a clean line plot
y_test_sorted = pd.Series(y_test).sort_values().reset_index(drop=True)
y_pred_sorted = pd.Series(y_pred).sort_values().reset_index(drop=True)

ax.plot(y_test_sorted, label="Actual Salary", color="blue", linewidth=2)
ax.plot(y_pred_sorted, label="Predicted Salary", color="red", linestyle="--", linewidth=2)

ax.set_xlabel("Sample Index")
ax.set_ylabel("Salary")
ax.set_title("Actual vs Predicted Salaries (Line Comparison)")
ax.legend()

st.pyplot(fig)