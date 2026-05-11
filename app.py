import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("telecom_churn_model.pkl")

st.set_page_config(page_title="Telecom Customer Churn Prediction")
st.title("📞 Telecom Customer Churn Prediction")

st.write("Enter customer details below to predict whether the customer will churn.")

# -----------------------------
# Input Fields
# -----------------------------
account_length = st.number_input("Account Length", min_value=0, value=100)
voice_plan = st.selectbox("Voice Plan", ["No", "Yes"])
voice_messages = st.number_input("Voice Messages", min_value=0, value=20)
intl_plan = st.selectbox("International Plan", ["No", "Yes"])
intl_mins = st.number_input("International Minutes", min_value=0.0, value=10.0)
intl_calls = st.number_input("International Calls", min_value=0, value=3)
intl_charge = st.number_input("International Charge", min_value=0.0, value=2.7)
day_mins = st.number_input("Day Minutes", min_value=0.0, value=200.0)
day_calls = st.number_input("Day Calls", min_value=0, value=100)
eve_calls = st.number_input("Evening Calls", min_value=0, value=100)
eve_charge = st.number_input("Evening Charge", min_value=0.0, value=17.0)
night_mins = st.number_input("Night Minutes", min_value=0.0, value=200.0)
night_calls = st.number_input("Night Calls", min_value=0, value=100)
night_charge = st.number_input("Night Charge", min_value=0.0, value=9.0)
customer_calls = st.number_input("Customer Service Calls", min_value=0, value=2)

# -----------------------------
# Encode Categorical Inputs
# -----------------------------
voice_plan = 1 if voice_plan == "Yes" else 0
intl_plan = 1 if intl_plan == "Yes" else 0

# -----------------------------
# Create Input DataFrame
# IMPORTANT:
# The feature names and order must match the data used to train the model.
# 'state' and 'Unnamed: 0' were removed, so they are not included here.
# -----------------------------
input_data = pd.DataFrame([{
    "account.length": account_length,
    "voice.plan": voice_plan,
    "voice.messages": voice_messages,
    "intl.plan": intl_plan,
    "intl.mins": intl_mins,
    "intl.calls": intl_calls,
    "intl.charge": intl_charge,
    "day.mins": day_mins,
    "day.calls": day_calls,
    "eve.calls": eve_calls,
    "eve.charge": eve_charge,
    "night.mins": night_mins,
    "night.calls": night_calls,
    "night.charge": night_charge,
    "customer.calls": customer_calls
}])

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict Churn"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")

    st.write(f"**Churn Probability:** {probability:.2%}")

    st.subheader("Input Summary")
    st.dataframe(input_data)