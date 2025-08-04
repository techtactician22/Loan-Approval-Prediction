import streamlit as st
import pandas as pd
import pickle as pk

# Load model and scaler
model = pk.load(open('model.pkl', 'rb'))
scaler = pk.load(open('scaler.pkl', 'rb'))

st.set_page_config(page_title="Loan Prediction App", layout="centered")
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>Loan Prediction App</h1>", unsafe_allow_html=True)
st.markdown("### Enter the details below to check your loan eligibility:")

# Layout with columns for better UX
col1, col2 = st.columns(2)

with col1:
    no_of_dep = st.text_input('Number of Dependents (0 to 5)', value="0")
    Annual_Income = st.text_input('Annual Income (in ₹)', value="500000")
    Loan_Amount = st.text_input('Loan Amount Requested (in ₹)', value="200000")
    Assets = st.text_input('Total Assets (in ₹)', value="1000000")

with col2:
    grad = st.radio('Education Status', ['Graduated', 'Not Graduated'])
    self_emp = st.radio('Self Employed?', ['Yes', 'No'])
    Loan_Dur = st.text_input('Loan Duration (in years)', value="5")
    Cibil = st.text_input('CIBIL Score (300 - 900 recommended)', value="750")

# Validate and parse inputs
def parse_int(val, default=0):
    try:
        return int(val)
    except:
        return default

# Encoding
grad_s = 1 if grad == 'Graduated' else 0
emp_s = 1 if self_emp == 'Yes' else 0

# Prediction button
if st.button("Predict Loan Approval"):
    # Convert all inputs to integers safely
    dep = parse_int(no_of_dep)
    income = parse_int(Annual_Income)
    loan_amt = parse_int(Loan_Amount)
    duration = parse_int(Loan_Dur)
    cibil = parse_int(Cibil)
    asset = parse_int(Assets)

    # Prepare input data
    pred_data = pd.DataFrame([[dep, grad_s, emp_s, income, loan_amt, duration, cibil, asset]],
                             columns=['no_of_dependents', 'education', 'self_employed',
                                      'income_annum', 'loan_amount', 'loan_term',
                                      'cibil_score', 'Assets'])

    # Scale and predict
    pred_data = scaler.transform(pred_data)
    predict = model.predict(pred_data)

    # Output
    if predict[0] == 1:
        st.success('🎉 Loan Is Approved!')
    else:
        st.error('❌ Loan Is Rejected')
