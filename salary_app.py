import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Step 1: Load dataset
data = pd.read_csv("salary_data.csv")

# Step 2: Encode categorical column (Education)
le = LabelEncoder()
data["Education"] = le.fit_transform(data["Education"])

# Step 3: Define features (X) and target (y)
X = data[["Experience", "Education", "Age"]]
y = data["Salary"]

# Step 4: Train the model
model = LinearRegression()
model.fit(X, y)

# Step 5: Predictions for dataset
data["Predicted_Salary"] = model.predict(X)

# Streamlit UI
st.title("💼 Salary Prediction System")

st.write("Enter employee details to predict salary:")

# Input fields
experience = st.number_input("Years of Experience", min_value=0, max_value=50, value=1)
education = st.selectbox("Education Level", le.classes_)
age = st.number_input("Age", min_value=18, max_value=70, value=25)

# Encode education
education_encoded = le.transform([education])[0]

# Prediction button
if st.button("Predict Salary"):
    new_data = [[experience, education_encoded, age]]
    prediction = model.predict(new_data)
    st.success(f"Predicted Salary: ₹{prediction[0]:,.2f}")

# Show chart of actual vs predicted
st.subheader("📊 Actual vs Predicted Salaries")
st.line_chart(data[["Salary", "Predicted_Salary"]])
