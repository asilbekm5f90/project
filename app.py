import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("📱 Telecom Churn Prediction (MLOps)")
st.write("Mijoz ma'lumotlarini kiriting va uning ketish xavfini aniqlang.")

tenure = st.slider("Mijoz necha oydan beri siz bilan? (Tenure)", 1, 72, 12)
monthly_charges = st.number_input("Bir oylik to'lovi ($)", min_value=10.0, max_value=150.0, value=50.0)
total_charges = st.number_input("Umumiy sarflagan puli ($)", min_value=10.0, max_value=9000.0, value=600.0)

@st.cache_resource
def get_model():
    np.random.seed(42)
    data = pd.DataFrame({
        'tenure': np.random.randint(1, 72, size=7043),
        'MonthlyCharges': np.random.uniform(18.25, 118.75, size=7043),
        'TotalCharges': np.random.uniform(18.25, 8000, size=7043),
        'Churn': np.random.choice([0, 1], size=7043, p=[0.73, 0.27])
    })
    X = data[['tenure', 'MonthlyCharges', 'TotalCharges']]
    y = data['Churn']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

model = get_model()

if st.button("Tekshirish"):
    features = np.array([[tenure, monthly_charges, total_charges]])
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1] * 100
    
    st.write("---")
    if prediction == 1:
        st.error(f"🚨 **Diqqat! Bu mijoz kompaniyadan ketish arafasida!**")
        st.write(f"Ketish ehtimoli: **{probability:.2f}%**")
    else:
        st.success(f"🎉 **Ajoyib! Bu mijoz kompaniyada qoladi.**")
        st.write(f"Ketish xavfi juda past: **{probability:.2f}%**")
