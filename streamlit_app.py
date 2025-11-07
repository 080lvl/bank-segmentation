import streamlit as st
import joblib
import pandas as pd

@st.cache_resource
def load_all():
    model = joblib.load('kmeans_model.joblib')
    scaler = joblib.load('scaler.joblib')
    descriptions = joblib.load('cluster_descriptions.joblib')
    return model, scaler, descriptions

kmeans, scaler, desc = load_all()

features = [
    'BALANCE', 'BALANCE_FREQUENCY', 'PURCHASES', 'ONEOFF_PURCHASES',
    'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'PURCHASES_FREQUENCY',
    'ONEOFF_PURCHASES_FREQUENCY', 'PURCHASES_INSTALLMENTS_FREQUENCY',
    'CASH_ADVANCE_FREQUENCY', 'CASH_ADVANCE_TRX', 'PURCHASES_TRX',
    'CREDIT_LIMIT', 'PAYMENTS', 'MINIMUM_PAYMENTS', 'PRC_FULL_PAYMENT', 'TENURE'
]

st.title("Сегментация клиентов банка")
st.write("Введите данные клиента:")

input_data = {}
for f in features:
    input_data[f] = st.number_input(f, value=0.0, step=0.01)

if st.button("Определить сегмент"):
    df = pd.DataFrame([input_data])
    scaled = scaler.transform(df)
    cluster = kmeans.predict(scaled)[0]
    st.success(f"Клиент в кластере: **{cluster}**")
    st.write(desc[cluster])