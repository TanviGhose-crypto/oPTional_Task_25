import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Attrition Predictor",
    layout="centered"
)

st.title("Employee Attrition Prediction")

model = joblib.load("best_model.pkl")
encoders = joblib.load("label_encoders.pkl")
columns = joblib.load("columns.pkl")

age = st.number_input("Age",18,60,30)

business = st.selectbox(
    "Business Travel",
    ["Travel_Rarely","Travel_Frequently","Non-Travel"]
)

department = st.selectbox(
    "Department",
    ["Sales","Research & Development","Human Resources"]
)

education = st.selectbox(
    "Education",
    [1,2,3,4,5]
)

gender = st.selectbox(
    "Gender",
    ["Male","Female"]
)

jobrole = st.selectbox(
    "Job Role",
    [
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manager",
        "Human Resources"
    ]
)

income = st.number_input(
    "Monthly Income",
    1000,
    25000,
    5000
)

overtime = st.selectbox(
    "Over Time",
    ["Yes","No"]
)

working = st.number_input(
    "Total Working Years",
    0,
    40,
    10
)

company = st.number_input(
    "Years At Company",
    0,
    40,
    5
)

if st.button("Predict"):

    data = pd.DataFrame([[
        age,
        business,
        department,
        education,
        gender,
        jobrole,
        income,
        overtime,
        working,
        company
    ]], columns=columns)

    for col in encoders:
        if col in data.columns:
            data[col] = encoders[col].transform(data[col])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("⚠️ Employee is likely to Leave.")
    else:
        st.success("✅ Employee is likely to Stay.")