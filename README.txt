Attrition Streamlit App

Files:
- attrition_rf_model.pkl  : Trained Random Forest model.
- feature_columns.json : Feature list (JSON).
- app.py : Streamlit app.
- requirements.txt : Dependencies.

Local Run:
1. pip install -r requirements.txt
2. streamlit run app.py

Deploy on Streamlit Cloud:
- Upload all files to a GitHub repo.
- Go to https://share.streamlit.io
- Select your repo and deploy.

NOTE:
Your input UI assumes dummy variables already match the model input.
