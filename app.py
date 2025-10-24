# app.py
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Credit Card Default Predictor",
    layout="wide",  # full width layout for landscape
    page_icon="💳"
)

st.title("💳 Credit Card Default Prediction")
st.markdown("Predict if a client will default next month based on their credit history.")

# ===================== LOAD MODEL & PREPROCESSOR =====================
@st.cache_resource
def load_model():
    model = joblib.load('models/best_model.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    with open('data/feature_names.json', 'r') as f:
        feature_names = json.load(f)
    return model, preprocessor, feature_names

model, preprocessor, feature_names = load_model()

# ===================== USER INPUT =====================
st.header("🔹 Client Information")

# Split main inputs into 3 columns for landscape
col1, col2, col3 = st.columns(3)

with col1:
    LIMIT_BAL = st.number_input("Credit Limit (NT dollars)", 1000, 1000000, 50000)
    SEX = st.selectbox("Sex (1=Male, 2=Female)", [1, 2])
    EDUCATION = st.selectbox("Education (1=Grad, 2=Uni, 3=High School, 4=Others)", [1, 2, 3, 4])

with col2:
    MARRIAGE = st.selectbox("Marriage (1=Married, 2=Single, 3=Others)", [1, 2, 3])
    AGE = st.slider("Age", 18, 80, 30)
    PAY_0 = st.slider("Repayment Status Sep (-2 to 8)", -2, 8, 0)

with col3:
    PAY_2 = st.slider("Repayment Status Aug (-2 to 8)", -2, 8, 0)
    PAY_3 = st.slider("Repayment Status Jul (-2 to 8)", -2, 8, 0)
    PAY_4 = st.slider("Repayment Status Jun (-2 to 8)", -2, 8, 0)

# Optional inputs in expander for bills and payments
with st.expander("💡 Bill & Payment History (Optional)"):
    for i in range(1, 7):
        col1, col2 = st.columns(2)
        with col1:
            st.number_input(f"BILL_AMT{i}", 0, 1000000, 0, key=f"BILL_AMT{i}")
        with col2:
            st.number_input(f"PAY_AMT{i}", 0, 1000000, 0, key=f"PAY_AMT{i}")

# ===================== PREDICTION FUNCTION =====================
def predict_loan(features_dict):
    input_df = pd.DataFrame([features_dict])
    processed_input = preprocessor.transform(input_df)
    processed_df = pd.DataFrame(processed_input, columns=feature_names)
    prediction = model.predict(processed_df)[0]
    probability = model.predict_proba(processed_df)[0]
    return {
        'prediction': 'DEFAULT' if prediction == 1 else 'NO DEFAULT',
        'confidence': probability[1] if prediction == 1 else probability[0],
        'probabilities': {
            'no_default': float(probability[0]),
            'default': float(probability[1])
        }
    }

# ===================== PREDICT BUTTON =====================
if st.button("Predict"):
    # Gather all features
    features = {
        'LIMIT_BAL': LIMIT_BAL,
        'SEX': SEX,
        'EDUCATION': EDUCATION,
        'MARRIAGE': MARRIAGE,
        'AGE': AGE,
        'PAY_0': PAY_0,
        'PAY_2': PAY_2,
        'PAY_3': PAY_3,
        'PAY_4': PAY_4,
        'PAY_5': st.session_state.get("PAY_AMT5", 0),
        'PAY_6': st.session_state.get("PAY_AMT6", 0),
        'BILL_AMT1': st.session_state.get("BILL_AMT1", 0),
        'BILL_AMT2': st.session_state.get("BILL_AMT2", 0),
        'BILL_AMT3': st.session_state.get("BILL_AMT3", 0),
        'BILL_AMT4': st.session_state.get("BILL_AMT4", 0),
        'BILL_AMT5': st.session_state.get("BILL_AMT5", 0),
        'BILL_AMT6': st.session_state.get("BILL_AMT6", 0),
        'PAY_AMT1': st.session_state.get("PAY_AMT1", 0),
        'PAY_AMT2': st.session_state.get("PAY_AMT2", 0),
        'PAY_AMT3': st.session_state.get("PAY_AMT3", 0),
        'PAY_AMT4': st.session_state.get("PAY_AMT4", 0),
        'PAY_AMT5': st.session_state.get("PAY_AMT5", 0),
        'PAY_AMT6': st.session_state.get("PAY_AMT6", 0)
    }

    result = predict_loan(features)
    st.success(f"Prediction: **{result['prediction']}**")
    st.info(f"Confidence: **{result['confidence']:.2%}**")
    st.json(result['probabilities'])

# ===================== OPTIONAL VISUALIZATION =====================
st.header("📊 Data Visualization (Optional)")

if st.checkbox("Show Sample Dataset"):
    try:
        df = pd.read_csv("data/raw/creditCardFraud.csv")
        st.dataframe(df, width=1200)  # wide dataframe with horizontal scroll

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
