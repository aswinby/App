
import streamlit as st
import pandas as pd
import joblib, json, os, numpy as np

st.set_page_config(page_title="Attrition Prediction", layout="centered")
st.title("🏢 Employee Attrition Prediction (Random Forest)")

MODEL_FILE = "attrition_rf_model.pkl"
FEATURE_FILE = "feature_columns.json"

# Load model and feature list
model = None
feature_cols = None

if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    st.success("✅ Model loaded")
else:
    st.error("❌ Model file not found.")

if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, "r") as f:
        feature_cols = json.load(f)
else:
    st.error("❌ Feature file not found.")

# Split numeric vs dummy (0/1) columns
continuous_cols = [
    'Age','DailyRate','DistanceFromHome','Education','EnvironmentSatisfaction',
    'HourlyRate','JobInvolvement','JobLevel','JobSatisfaction','MonthlyIncome',
    'MonthlyRate','NumCompaniesWorked','PercentSalaryHike','PerformanceRating',
    'RelationshipSatisfaction','StockOptionLevel','TotalWorkingYears',
    'TrainingTimesLastYear','WorkLifeBalance','YearsAtCompany','YearsInCurrentRole',
    'YearsSinceLastPromotion','YearsWithCurrManager'
]

dummy_cols = [c for c in feature_cols if c not in continuous_cols]

st.header("Enter Employee Information")

col1, col2 = st.columns(2)
input_values = {}

# Numeric Inputs
with col1:
    st.subheader("Numeric Inputs")
    for col in continuous_cols:
        if col in feature_cols:
            # Default values
            if col in ['Age']:
                default = 30
                min_v, max_v = 18, 60
            elif col in ['MonthlyIncome', 'MonthlyRate', 'DailyRate']:
                default = 5000
                min_v, max_v = 100, 200000
            else:
                default = 1
                min_v, max_v = 0, 40

            input_values[col] = st.number_input(col, value=float(default), min_value=float(min_v), max_value=float(max_v))

# Dummy Inputs
with col2:
    st.subheader("Categorical Flags (One-Hot Dummies)")
    for col in dummy_cols:
        label = col.replace("_", " ")
        input_values[col] = 1 if st.checkbox(label, value=False) else 0

# Preview
input_df = pd.DataFrame([input_values], columns=feature_cols)
st.subheader("Input Preview")
st.dataframe(input_df.T)

# Predict
if st.button("🔮 Predict Attrition"):
    if model is None:
        st.error("Model not loaded.")
    else:
        X_pred = input_df.fillna(0).astype(float)
        pred = model.predict(X_pred)[0]

        try:
            pred_proba = model.predict_proba(X_pred)[0]
        except:
            pred_proba = None

        st.write("---")
        if pred == 1:
            st.error("⚠️ Predicted Attrition: YES (1)")
        else:
            st.success("✅ Predicted Attrition: NO (0)")

        if pred_proba is not None:
            st.write("Prediction Probabilities:", {
                "No (0)": round(float(pred_proba[0]), 3),
                "Yes (1)": round(float(pred_proba[1]), 3)
            })

st.caption("This app expects encoded features exactly matching feature_columns.json")
