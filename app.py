import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(page_title="Churn Prediction", layout="wide", initial_sidebar_state="expanded")

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

@st.cache_data
def load_and_preprocess_data(filepath="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    """Load and preprocess the Telco churn dataset."""
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Loaded dataset with shape: {df.shape}")
        
        # Handle missing values
        df = df.fillna(df.mode().iloc[0])
        
        # Separate features and target
        if 'Churn' in df.columns:
            # Convert churn to numeric (0/1)
            y = df['Churn'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
            X = df.drop(['Churn', 'customerID'], axis=1, errors='ignore')
        else:
            raise ValueError("'Churn' column not found in dataset")
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # One-hot encode categorical variables
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        # Store column names for later use
        feature_names = X.columns.tolist()
        
        logger.info(f"Preprocessed features shape: {X.shape}")
        return X, y, feature_names, categorical_cols, numerical_cols
    
    except FileNotFoundError:
        logger.error(f"Dataset not found at {filepath}")
        st.error(f"Dataset not found. Please ensure '{filepath}' exists.")
        st.stop()

# ============================================================================
# MODEL TRAINING
# ============================================================================

@st.cache_data
def train_model(X, y):
    """Train XGBoost classifier with 80/20 split."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train XGBoost model
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        eval_metric='logloss'
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Log evaluation metrics
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION REPORT")
    logger.info("=" * 60)
    logger.info("\nClassification Report:")
    logger.info(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    logger.info(f"ROC-AUC Score: {roc_auc:.4f}")
    logger.info("=" * 60)
    
    return model, scaler, X_train_scaled, X_test_scaled, y_test, y_pred_proba

# ============================================================================
# STREAMLIT APP
# ============================================================================

def main():
    st.title("🔮 Customer Churn Prediction System")
    st.markdown("---")
    
    # Load data
    X, y, feature_names, categorical_cols, numerical_cols = load_and_preprocess_data()
    
    # Train model
    model, scaler, X_train_scaled, X_test_scaled, y_test, y_pred_proba = train_model(X, y)
    
    # ========== SIDEBAR: USER INPUTS ==========
    st.sidebar.header("📊 Customer Profile")
    
    # Get default values from dataset
    tenure_default = int(X[X.columns[X.columns.str.contains('Tenure', case=False, regex=True)][0]].median()) if any(X.columns.str.contains('Tenure', case=False, regex=True)) else 30
    monthly_charges_default = int(X[X.columns[X.columns.str.contains('MonthlyCharges', case=False, regex=True)][0]].median()) if any(X.columns.str.contains('MonthlyCharges', case=False, regex=True)) else 65
    
    tenure = st.sidebar.slider("📅 Tenure (months)", min_value=0, max_value=72, value=tenure_default, step=1)
    monthly_charges = st.sidebar.slider("💰 Monthly Charges ($)", min_value=0.0, max_value=150.0, value=float(monthly_charges_default), step=1.0)
    
    contract_type = st.sidebar.selectbox("📋 Contract Type", options=["Month-to-month", "One year", "Two year"])
    tech_support = st.sidebar.selectbox("🛠️ Tech Support", options=["Yes", "No"])
    
    # ========== PREDICTION ==========
    # Create input dataframe matching training data structure
    input_data = pd.DataFrame([[0.0] * len(feature_names)], columns=feature_names)
    
    # Set user input values
    tenure_col = [col for col in feature_names if 'Tenure' in col]
    if tenure_col:
        input_data[tenure_col[0]] = tenure
    
    monthly_charges_col = [col for col in feature_names if 'MonthlyCharges' in col]
    if monthly_charges_col:
        input_data[monthly_charges_col[0]] = monthly_charges
    
    # Contract type
    for col in feature_names:
        if 'Contract' in col:
            if f'Contract_{contract_type}' == col:
                input_data[col] = 1
    
    # Tech support
    for col in feature_names:
        if 'TechSupport' in col and tech_support == "Yes":
            if 'TechSupport_Yes' in col:
                input_data[col] = 1
    
    # Scale input
    input_scaled = scaler.transform(input_data)
    
    # Get prediction
    churn_prob = model.predict_proba(input_scaled)[0, 1] * 100
    
    # Determine risk level
    if churn_prob < 30:
        risk_level = "🟢 LOW RISK"
        risk_color = "#00AA00"
    elif churn_prob < 60:
        risk_level = "🟡 MEDIUM RISK"
        risk_color = "#FFA500"
    else:
        risk_level = "🔴 HIGH RISK"
        risk_color = "#FF0000"
    
    # ========== MAIN PANEL: DISPLAY RESULTS ==========
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Churn Probability", f"{churn_prob:.1f}%", delta=None)
    
    with col2:
        st.markdown(f"<h3 style='color: {risk_color};'>{risk_level}</h3>", unsafe_allow_html=True)
    
    with col3:
        st.metric("Model Accuracy (Test Set)", f"{(1 - (y_test != model.predict(X_test_scaled)).mean()) * 100:.1f}%")
    
    st.markdown("---")
    
    # Feature importance chart
    st.subheader("📈 Top Feature Importance")
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[-10:]  # Top 10 features
    
    importance_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices],
        'Importance': importances[indices]
    }).sort_values('Importance', ascending=True)
    
    fig = px.bar(importance_df, x='Importance', y='Feature', 
                orientation='h',
                title='Top 10 Features Driving Prediction',
                labels={'Importance': 'Importance Score', 'Feature': 'Feature'},
                color='Importance',
                color_continuous_scale='Viridis')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Model performance summary
    st.markdown("---")
    st.subheader("📊 Model Performance Summary")
    col_perf1, col_perf2 = st.columns(2)
    
    with col_perf1:
        st.info(f"**Training Set Size:** {len(X_train_scaled)} samples\n**Test Set Size:** {len(X_test_scaled)} samples")
    
    with col_perf2:
        roc_auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])
        st.success(f"**ROC-AUC Score:** {roc_auc:.4f}")

if __name__ == "__main__":
    main()
