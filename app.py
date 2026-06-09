import streamlit as st
import pickle
import numpy as np

# Load model dan scaler
with open('lr_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📡")

st.title("📡 Telco Customer Churn Prediction")
st.markdown("Model: **Logistic Regression** | Accuracy: **80.62%**")
st.markdown("---")

st.subheader("Masukkan Data Customer")

# Input fitur (4+ parameter sesuai syarat tugas)
tenure = st.slider("Tenure (bulan)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=150.0, value=50.0)
total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)
contract = st.selectbox("Contract Type", options=["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", options=["DSL", "Fiber optic", "No"])
paperless_billing = st.selectbox("Paperless Billing", options=["Yes", "No"])
tech_support = st.selectbox("Tech Support", options=["Yes", "No"])

# Encode input manual
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
binary_map = {"Yes": 1, "No": 0}

contract_enc = contract_map[contract]
internet_enc = internet_map[internet_service]
paperless_enc = binary_map[paperless_billing]
techsupport_enc = binary_map[tech_support]
charges_ratio = monthly_charges / (total_charges + 1)

# Susun input sesuai urutan fitur waktu training
# Kolom: gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService,
#         MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
#         DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
#         Contract, PaperlessBilling, PaymentMethod, MonthlyCharges,
#         TotalCharges, ChargesRatio

input_data = np.array([[
    0,                  # gender (default: Female)
    0,                  # SeniorCitizen (default: No)
    0,                  # Partner (default: No)
    0,                  # Dependents (default: No)
    tenure,             # tenure
    1,                  # PhoneService (default: Yes)
    0,                  # MultipleLines (default: No)
    internet_enc,       # InternetService
    0,                  # OnlineSecurity (default: No)
    0,                  # OnlineBackup (default: No)
    0,                  # DeviceProtection (default: No)
    techsupport_enc,    # TechSupport
    0,                  # StreamingTV (default: No)
    0,                  # StreamingMovies (default: No)
    contract_enc,       # Contract
    paperless_enc,      # PaperlessBilling
    0,                  # PaymentMethod (default: Electronic check)
    monthly_charges,    # MonthlyCharges
    total_charges,      # TotalCharges
    charges_ratio       # ChargesRatio
]])

# Scale kolom numerik (index: tenure=4, MonthlyCharges=17, TotalCharges=18, ChargesRatio=19)
input_data[:, [4, 17, 18, 19]] = scaler.transform(input_data[:, [4, 17, 18, 19]])

# Prediksi
if st.button("🔍 Prediksi Churn"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ Customer diprediksi **CHURN** dengan probabilitas **{probability:.1%}**")
    else:
        st.success(f"✅ Customer diprediksi **TIDAK CHURN** dengan probabilitas **{1-probability:.1%}**")