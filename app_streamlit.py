"""
Streamlit UI untuk Customer Churn Classifier yang dihosting di SageMaker Endpoint.
"""

import json
import os
import boto3
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError

# Mengambil konfigurasi dari environment variables atau menggunakan default churn-endpoint
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "churn-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")

@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)

def invoke_endpoint(features: list) -> dict:
    runtime = get_runtime_client()
    # Payload dibungkus ke dalam key "instances" sesuai format input_fn
    payload = {"instances": [features]}
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read().decode("utf-8"))

st.title("📊 Customer Churn Predictor")
st.write("Masukkan data pelanggan di bawah ini untuk memprediksi risiko Churn via SageMaker.")

# 1. Setup User Inputs berdasarkan fitur dataset Churn Anda
st.header("Profil Pelangan")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (Usia)", min_value=1, max_value=100, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    tenure = st.number_input("Tenure (Bulan Berlangganan)", min_value=0, max_value=120, value=12)
    usage_frequency = st.slider("Usage Frequency (Frekuensi Penggunaan bulanan)", 0, 50, 15)
    support_calls = st.slider("Support Calls (Jumlah Panggilan Bantuan)", 0, 20, 2)

with col2:
    payment_delay = st.slider("Payment Delay (Keterlambatan Pembayaran dalam Hari)", 0, 30, 0)
    subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
    contract_length = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Annual"])
    total_spend = st.number_input("Total Spend (Total Pengeluaran)", min_value=0.0, value=500.0)
    last_interaction = st.slider("Last Interaction (Hari sejak interaksi terakhir)", 0, 30, 7)

# Trigger Prediksi
if st.button("Predict Churn Risk", type="primary"):
    # Susunan list fitur harus sama persis urutannya dengan FEATURE_NAMES di inference.py
    features = [
        age,
        gender,
        tenure,
        usage_frequency,
        support_calls,
        payment_delay,
        subscription_type,
        contract_length,
        total_spend,
        last_interaction
    ]
    
    try:
        with st.spinner("Menghubungi SageMaker Endpoint..."):
            result = invoke_endpoint(features)
        
        # Mengambil hasil parsing dari model
        label = result["labels"][0]
        probs = result["probabilities"][0]
        
        st.subheader("Hasil Analisis:")
        if label == "Churn":
            st.error(f"⚠️ Pelanggan diprediksi akan **CHURN** (Peluang: {probs[1]*100:.2f}%)")
        else:
            st.success(f"✅ Pelanggan diprediksi **TETAP BERLANGGANAN** (Peluang: {probs[0]*100:.2f}%)")
            
    except NoCredentialsError:
        st.error(
            "AWS Credentials tidak ditemukan. Jika dijalankan di EC2, pastikan LabInstanceProfile terpasang. "
            "Jika dijalankan lokal, konfigurasikan ~/.aws/credentials."
        )
    except ClientError as e:
        st.error(f"AWS SageMaker Error: {e}")