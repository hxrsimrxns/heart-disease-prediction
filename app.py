import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import os
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression

# ==========================================
# 1. DATABASE CONNECTIVITY (SQLITE)
# ==========================================
@st.cache_resource
def init_db():
    try:
        # Connects locally with zero external configurations needed
        conn = sqlite3.connect("medical_records.db", check_same_thread=False)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER,
                sex INTEGER,
                cp INTEGER,
                trestbps INTEGER,
                chol INTEGER,
                fbs INTEGER,
                restecg INTEGER,
                thalach INTEGER,
                exang INTEGER,
                oldpeak REAL,
                slope INTEGER,
                ca INTEGER,
                thal INTEGER,
                prediction TEXT,
                prob REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        return conn, cursor
    except Exception as e:
        st.error(f"Database Connection Error: {e}")
        st.stop()

conn, cursor = init_db()

# ==========================================
# 2. ML MODEL SETUP (SCIKIT-LEARN)
# ==========================================
@st.cache_resource
def load_or_train_model():
    model_path = "heart_model.pkl"
    
    # Load the model if it exists
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    
    # Fallback: Automatically train a baseline LogisticRegression model 
    np.random.seed(42)
    X_train = np.random.randn(200, 12)
    y_train = (X_train[:, 0]*0.3 + X_train[:, 2]*0.6 - X_train[:, 7]*0.4 + X_train[:, 8]*0.5 > 0).astype(int)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    return model

model = load_or_train_model()

# ==========================================
# 3. APP CONFIGURATION & NAVIGATION
# ==========================================
st.set_page_config(page_title="Interactive AI Health Predictor", layout="wide")
st.sidebar.title("Core Navigation")
menu = st.sidebar.radio("Go to:", ["Predict Risk", "Analytics Dashboard", "Manage Records"])

# ==========================================
# PAGE 1: PREDICT RISK
# ==========================================
if menu == "Predict Risk":
    st.title("Patient Risk Prediction")
    st.markdown("Adjust the patient parameters using the interactive sliders below.")
    
    with st.form("interactive_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 29, 80, 50)
            trestbps = st.slider("Resting Blood Pressure", 90, 200, 120)
            thalach = st.slider("Max Heart Rate (thalach)", 70, 210, 150)
            oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.2, 1.0, step=0.1)
        with col2:
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Male (1)" if x==1 else "Female (0)")
            cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
            restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
            slope = st.selectbox("Slope of Peak ST (slope)", [0, 1, 2])
        with col3:
            chol = st.slider("Cholesterol", 120, 570, 200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 (fbs)", [0, 1])
            exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
            ca = st.selectbox("Major Vessels Colored (ca)", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thalassemia (thal)", [1, 2, 3])
            
        submitted = st.form_submit_button("Analyze Patient", use_container_width=True)
        
    if submitted:
        # Standardize standard inputs values to match normal distributions
        input_features = np.array([[
            (age - 54) / 9, sex, cp, (trestbps - 131) / 17, (chol - 246) / 51, 
            fbs, restecg, (thalach - 149) / 22, exang, oldpeak, ca, thal
        ]])
        
        # Scikit-learn Prediction logic
        prob = float(model.predict_proba(input_features)[0][1])
        prediction_result = "High Risk" if prob > 0.5 else "Low Risk"
        
        # Interactive Gauge Chart Configuration
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            title = {'text': f"Risk Probability: {prediction_result}"},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkred" if prob > 0.5 else "darkgreen"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 100], 'color': "lightcoral"}
                ]
            }
        ))
        
        c1, c2 = st.columns([1, 2])
        with c1:
            if prediction_result == "High Risk":
                st.error("⚠️ Critical Risk Detected. Immediate consultation recommended.")
            else:
                st.success("✅ Low Risk. Maintain healthy lifestyle.")
        with c2:
            st.plotly_chart(fig, use_container_width=True)
            
        # SQLite Database Insertion
        query = '''INSERT INTO patients (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, prediction, prob) 
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'''
        values = (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, prediction_result, prob)
        cursor.execute(query, values)
        conn.commit()
        st.toast('Record Saved to Local SQLite Database!', icon='💾')

# ==========================================
# PAGE 2: ANALYTICS DASHBOARD
# ==========================================
elif menu == "Analytics Dashboard":
    st.title("📊 Clinical Data Analytics")
    df = pd.read_sql_query("SELECT * FROM patients", conn)
    
    if df.empty:
        st.warning("No data available in the database yet. Predict some risks first!")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Patients Evaluated", len(df))
        col2.metric("High Risk Cases", len(df[df['prediction'] == 'High Risk']))
        col3.metric("Average Age", f"{df['age'].mean():.1f} Yrs")
        st.divider()
        
        c1, c2 = st.columns(2)
        with c1:
            fig_pie = px.pie(df, names='prediction', title="Distribution of Risk Classes", hole=0.4, 
                             color='prediction', color_discrete_map={'High Risk':'red', 'Low Risk':'green'})
            st.plotly_chart(fig_pie, use_container_width=True)
        with c2:
            fig_scatter = px.scatter(df, x='age', y='chol', color='prediction', size='prob', 
                                     title="Age vs Cholesterol by Risk", hover_data=['trestbps', 'thalach'], 
                                     color_discrete_map={'High Risk':'red', 'Low Risk':'green'})
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        fig_hist = px.histogram(df, x='age', color='prediction', barmode='group', 
                                title="Age Demographics by Risk Status", color_discrete_map={'High Risk':'red', 'Low Risk':'green'})
        st.plotly_chart(fig_hist, use_container_width=True)

# ==========================================
# PAGE 3: MANAGE RECORDS
# ==========================================
elif menu == "Manage Records":
    st.title("🗄️ Patient Database")
    df = pd.read_sql_query("SELECT * FROM patients ORDER BY id DESC", conn)
    
    if not df.empty:
        st.dataframe(df, use_container_width=True)
        st.subheader("Delete Record")
        del_id = st.number_input("Enter Patient ID to delete:", min_value=0, step=1)
        if st.button("Delete Record"):
            cursor.execute("DELETE FROM patients WHERE id = ?", (del_id,))
            conn.commit()
            st.success(f"Record {del_id} deleted successfully. Please refresh the page.")
    else:
        st.info("Database is currently empty.")
