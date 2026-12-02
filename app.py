import pickle
import pandas as pd
import streamlit as st

@st.cache_resource
def load_artifacts():
    with open("loan_model.pkl", "rb") as f:
        return pickle.load(f)

art = load_artifacts()
model, scaler = art["model"], art["scaler"]
encoders, cols = art["encoders"], art["feature_columns"]

st.title("Loan Approval Predictor")

# Dropdown options come straight from the encoders, so they always match training
gender = st.selectbox("Gender", encoders["Gender"].classes_)
married = st.selectbox("Married", encoders["Married"].classes_)
dependents = st.selectbox("Dependents", encoders["Dependents"].classes_)
education = st.selectbox("Education", encoders["Education"].classes_)
self_emp = st.selectbox("Self Employed", encoders["Self_Employed"].classes_)
property_area = st.selectbox("Property Area", encoders["Property_Area"].classes_)

app_income = st.number_input("Applicant Income", min_value=0, value=5000)
co_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan_amt = st.number_input("Loan Amount (in thousands)", min_value=0, value=120)
term = st.number_input("Loan Amount Term (months)", min_value=0, value=360)
credit = st.selectbox("Credit History", [1.0, 0.0],
                      format_func=lambda x: "Good" if x == 1.0 else "Bad")

if st.button("Predict"):
    row = pd.DataFrame([{
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_emp,
        "ApplicantIncome": app_income, "CoapplicantIncome": co_income,
        "LoanAmount": loan_amt, "Loan_Amount_Term": term,
        "Credit_History": credit, "Property_Area": property_area,
    }])

    # Encode text columns with the same encoders used in training
    for col in row.select_dtypes(include="object").columns:
        row[col] = encoders[col].transform(row[col])

    row = row[cols]                       # enforce training column order
    pred = model.predict(scaler.transform(row))[0]
    label = encoders["Loan_Status"].inverse_transform([pred])[0]

    if label == "Y":
        st.success("Loan likely to be APPROVED")
    else:
        st.error("Loan likely to be REJECTED")