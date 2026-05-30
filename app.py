# ====================================================
# app.py — Customer Churn Predictor
# ====================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS LOAD ---
def load_css(file_name):
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# --- MODEL LOAD ---
@st.cache_resource
def load_artifacts():
    model  = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("feature_columns.json", "r") as f:
        cols = json.load(f)
    return model, scaler, cols

model, scaler, feature_cols = load_artifacts()

# Scaler was fitted on these 4 columns exactly
SCALE_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "num_services"]

# -------------------------------------------------------
# HEADER
# -------------------------------------------------------
st.markdown('<div class="main-header">', unsafe_allow_html=True)
st.title("Telecom Customer Churn Prediction")
st.markdown(
    "Predict whether a telecom customer is likely to churn using a machine learning model."
)
st.markdown('</div>', unsafe_allow_html=True)
st.divider()

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="sidebar-title">Customer Information</p>', unsafe_allow_html=True)
    st.markdown("Enter customer details to generate a churn prediction.")
    st.divider()

    st.markdown("### Usage & Billing")
    tenure = st.slider("Customer Tenure (Months)", 0, 72, 12, help="Customer relationship duration in months")
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges = st.number_input(
        "Total Charges ($)", 0.0, 10000.0,
        value=round(float(tenure * monthly_charges), 2), step=10.0
    )
    num_services = st.slider("Number of Services", 0, 8, 3,
        help="Total subscribed services such as phone, internet, TV, security, etc.")

    st.divider()
    st.markdown("### Subscription Details")
    contract = st.selectbox("Contract Type",
        ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service",
        ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])

    st.divider()
    st.markdown("### Customer Demographics")
    gender     = st.radio("Gender", ["Male", "Female"], horizontal=True)
    senior     = st.checkbox("Senior Citizen")
    partner    = st.checkbox("Has Partner")
    dependents = st.checkbox("Has Dependents")
    paperless  = st.checkbox("Paperless Billing", value=True)

    st.divider()
    st.markdown("### Additional Services")
    phone_service = st.checkbox("Phone Service", value=True)
    multi_lines   = st.checkbox("Multiple Lines")
    online_sec    = st.checkbox("Online Security")
    online_backup = st.checkbox("Online Backup")
    device_prot   = st.checkbox("Device Protection")
    tech_support  = st.checkbox("Tech Support")
    streaming_tv  = st.checkbox("Streaming TV")
    streaming_mov = st.checkbox("Streaming Movies")

    auto_payment = 1 if payment in [
        "Bank transfer (automatic)", "Credit card (automatic)"
    ] else 0

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------
def build_and_predict():
    row = {col: 0 for col in feature_cols}

    # Numeric
    row["tenure"]           = tenure
    row["MonthlyCharges"]   = monthly_charges
    row["TotalCharges"]     = total_charges
    row["num_services"]     = num_services
    row["auto_payment"]     = auto_payment
    row["SeniorCitizen"]    = 1 if senior      else 0
    row["gender"]           = 1 if gender == "Male" else 0
    row["Partner"]          = 1 if partner     else 0
    row["Dependents"]       = 1 if dependents  else 0
    row["PhoneService"]     = 1 if phone_service else 0
    row["PaperlessBilling"] = 1 if paperless   else 0

    # MultipleLines
    if not phone_service:
        row["MultipleLines_No phone service"] = 1
    elif multi_lines:
        row["MultipleLines_Yes"] = 1

    # Internet
    if internet == "Fiber optic":
        row["InternetService_Fiber optic"] = 1
    elif internet == "No":
        row["InternetService_No"] = 1
        for k in ["OnlineSecurity_No internet service","OnlineBackup_No internet service",
                  "DeviceProtection_No internet service","TechSupport_No internet service",
                  "StreamingTV_No internet service","StreamingMovies_No internet service"]:
            if k in row: row[k] = 1
    else:
        if online_sec:    row["OnlineSecurity_Yes"]   = 1
        if online_backup: row["OnlineBackup_Yes"]     = 1
        if device_prot:   row["DeviceProtection_Yes"] = 1
        if tech_support:  row["TechSupport_Yes"]      = 1
        if streaming_tv:  row["StreamingTV_Yes"]      = 1
        if streaming_mov: row["StreamingMovies_Yes"]  = 1

    # Contract
    if contract == "One year":   row["Contract_One year"]  = 1
    elif contract == "Two year": row["Contract_Two year"]  = 1

    # Payment
    if payment == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1
    elif payment == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1
    elif payment == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1

    # Tenure group
    if 13 <= tenure <= 24:  row["tenure_group_Growing"] = 1
    elif 25 <= tenure <= 48: row["tenure_group_Mature"]  = 1
    elif tenure > 48:        row["tenure_group_Loyal"]   = 1

    # Build DataFrame
    input_df = pd.DataFrame([row])[feature_cols]

    # Scale only the 4 cols scaler was fitted on
    input_scaled = input_df.copy()
    input_scaled[SCALE_COLS] = scaler.transform(input_df[SCALE_COLS])

    pred  = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]
    return pred, proba

prediction, probability = build_and_predict()
churn_prob = round(probability[1] * 100, 1)
stay_prob  = round(probability[0] * 100, 1)

# -------------------------------------------------------
# MAIN UI
# -------------------------------------------------------
left, right = st.columns([1.2, 1], gap="large")

with left:
    st.subheader("Prediction Results")

    # Big metric
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Churn Probability", f"{churn_prob}%")
    with col_b:
        st.metric("Retention Probability", f"{stay_prob}%")

    st.progress(int(churn_prob))
    st.markdown("")

    if churn_prob >= 70:
        st.error(
            "**High Churn Risk**\n\n"
            "Recommended Action: Consider retention offers, discounts, or service upgrades."
        )

    elif churn_prob >= 40:
        st.warning(
            "**Moderate Churn Risk**\n\n"
            "Recommended Action: Engage the customer through retention campaigns and proactive support."
        )

    else:
        st.success(
            "**Low Churn Risk**\n\n"
            "Recommended Action: Explore upselling and cross-selling opportunities."
        )

    st.divider()
    st.markdown("### Key Risk Factors")

    risks, greens = [], []
    if tenure <= 12:
        risks.append("New customer (0–12 months) — historically higher churn risk")
    else:
        greens.append(f"Long-term customer ({tenure} months) — strong loyalty indicator")

    if contract == "Month-to-month":
        risks.append("Month-to-month contract — associated with higher churn rates")
    else:
        greens.append(f"{contract} contract — improves customer retention")

    if internet == "Fiber optic":
        risks.append("Fiber optic service — elevated churn probability")

    if payment == "Electronic check":
        risks.append("Electronic check payment method — churn indicator")
    elif auto_payment == 1:
        greens.append("Automatic payment enabled — positive engagement signal")

    if monthly_charges > 80:
        risks.append(f"High monthly charges (${monthly_charges}) — potential value concern")

    if num_services <= 1:
        risks.append("Low service adoption — limited customer engagement")
    elif num_services >= 4:
        greens.append(f"{num_services} subscribed services — strong engagement indicator")

    if risks:
        for r in risks:
            st.write(f"• {r}")
    else:
        st.success("No significant risk factors identified.")

    if greens:
        st.markdown("### Positive Indicators")
        for g in greens:
            st.write(f"• {g}")

with right:
    st.subheader("Customer Profile Summary")
    profile_df = pd.DataFrame({
        "Detail": ["Tenure","Monthly","Total Paid","Contract","Internet","Payment","Gender","Senior","Services"],
        "Value":  [f"{tenure} months", f"${monthly_charges}", f"${total_charges:,.0f}",
                   contract, internet, payment, gender,
                   "Yes" if senior else "No", f"{num_services}"]
    })
    st.dataframe(profile_df, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("### What-If Analysis")
    scenarios = []
    if contract == "Month-to-month":
        scenarios.append(
            "**Switch to a Two-Year Contract** → Churn probability is expected to decrease significantly."
        )

    if tenure <= 12:
        scenarios.append(
            "**Increase customer tenure by 12 months** → Customer moves into a more stable retention segment."
        )

    if auto_payment == 0:
        scenarios.append(
            "**Enable automatic payments** → Customer engagement and retention may improve."
        )

    if num_services <= 2:
        scenarios.append(
            "**Add additional services** → Higher service adoption often reduces churn risk."
        )

    if not scenarios:
        st.info(
            "The customer already demonstrates strong retention characteristics. "
            "Consider upselling opportunities."
        )
    else:
        for s in scenarios:
            st.markdown(f"- {s}")

st.divider()
st.subheader("Model Information")
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("Model", "Random Forest")
c2.metric("Training Samples", "5,625")
c3.metric("Accuracy", "79.2%")
c4.metric("ROC-AUC", "84.6%")
c5.metric("Features", "35")
st.caption(
    "Built using the Telco Customer Churn Dataset | Random Forest Classifier | Class Weight Balanced"
)