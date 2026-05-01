import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
import logging

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor | Ansar Kamal",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0F1117; }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: #1E2130;
        border: 1px solid #2D3250;
        border-radius: 12px;
        padding: 16px 20px;
    }

    /* Risk card */
    .risk-card {
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        font-size: 22px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
    .risk-low    { background: #0D2B1F; border: 1px solid #1DB954; color: #1DB954; }
    .risk-medium { background: #2B2000; border: 1px solid #FFA500; color: #FFA500; }
    .risk-high   { background: #2B0D0D; border: 1px solid #E24B4A; color: #E24B4A; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #1A1D2E;
        border-right: 1px solid #2D3250;
    }

    /* Section headers */
    .section-header {
        font-size: 13px;
        font-weight: 600;
        color: #7B8CDE;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin: 24px 0 8px;
    }

    /* Divider */
    hr { border-color: #2D3250; }

    /* Footer */
    .footer {
        text-align: center;
        color: #444;
        font-size: 12px;
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid #2D3250;
    }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_and_preprocess_data(filepath="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    df = pd.read_csv(filepath)
    df = df.fillna(df.mode().iloc[0])

    y = df['Churn'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    X = df.drop(['Churn', 'customerID'], axis=1, errors='ignore')

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols   = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    return X, y, X.columns.tolist(), categorical_cols, numerical_cols


# ── Model training ────────────────────────────────────────────────────────────
@st.cache_data
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0, eval_metric='logloss'
    )
    model.fit(Xtr, y_train)

    y_pred       = model.predict(Xte)
    y_pred_proba = model.predict_proba(Xte)[:, 1]
    roc_auc      = roc_auc_score(y_test, y_pred_proba)
    accuracy     = (y_pred == y_test).mean()

    return model, scaler, Xtr, Xte, y_test, y_pred, y_pred_proba, roc_auc, accuracy


# ── Main app ──────────────────────────────────────────────────────────────────
def main():

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
        <div style='padding: 8px 0 4px;'>
            <h1 style='color:#7B8CDE; margin:0; font-size:32px;'>🔮 Customer Churn Predictor</h1>
            <p style='color:#555; margin:4px 0 0; font-size:14px;'>
                Real-time churn risk scoring · XGBoost · Telco Dataset · Built by
                <a href='https://www.linkedin.com/in/ansar-kamal-268045330/' target='_blank'
                    style='color:#7B8CDE; text-decoration:none;'>Ansar Kamal</a>
            </p>
        </div>
        <hr>
    """, unsafe_allow_html=True)

    # ── Load & train ──────────────────────────────────────────────────────────
    X, y, feature_names, cat_cols, num_cols = load_and_preprocess_data()
    model, scaler, Xtr, Xte, y_test, y_pred, y_pred_proba, roc_auc, accuracy = train_model(X, y)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 👤 Customer Profile")
        st.markdown("Adjust the inputs to score a customer in real time.")
        st.markdown("---")

        st.markdown('<div class="section-header">Contract & Tenure</div>', unsafe_allow_html=True)
        tenure          = st.slider("Tenure (months)", 0, 72, 30)
        contract_type   = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

        st.markdown('<div class="section-header">Billing</div>', unsafe_allow_html=True)
        monthly_charges = st.slider("Monthly Charges ($)", 0.0, 150.0, 65.0, step=1.0)

        st.markdown('<div class="section-header">Services</div>', unsafe_allow_html=True)
        tech_support    = st.selectbox("Tech Support", ["Yes", "No"])
        internet_service= st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        st.markdown("---")
        st.caption("Model: XGBoost · Dataset: IBM Telco")

    # ── Build input vector ────────────────────────────────────────────────────
    inp = pd.DataFrame([[0.0] * len(feature_names)], columns=feature_names)

    for col in feature_names:
        if 'tenure' in col.lower():           inp[col] = tenure
        if 'monthlycharges' in col.lower():   inp[col] = monthly_charges
        if f'Contract_{contract_type}' == col: inp[col] = 1
        if 'TechSupport_Yes' == col and tech_support == "Yes": inp[col] = 1
        if f'InternetService_{internet_service}' == col:       inp[col] = 1

    inp_scaled  = scaler.transform(inp)
    churn_prob  = model.predict_proba(inp_scaled)[0, 1] * 100

    if churn_prob < 30:
        risk_label = "🟢 LOW RISK"
        risk_class = "risk-low"
        advice     = "This customer is stable. Focus retention efforts elsewhere."
    elif churn_prob < 60:
        risk_label = "🟡 MEDIUM RISK"
        risk_class = "risk-medium"
        advice     = "Monitor this customer. Consider a loyalty offer."
    else:
        risk_label = "🔴 HIGH RISK"
        risk_class = "risk-high"
        advice     = "Act now. Offer a discount or contract upgrade immediately."

    # ── KPI Row ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Live Prediction</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric("Churn Probability", f"{churn_prob:.1f}%")
    with k2:
        st.metric("Model Accuracy", f"{accuracy*100:.1f}%")
    with k3:
        st.metric("ROC-AUC Score", f"{roc_auc:.3f}")
    with k4:
        st.metric("Training Samples", f"{len(Xtr):,}")

    # Risk card
    st.markdown(f"""
        <div class='risk-card {risk_class}'>{risk_label}</div>
        <p style='color:#888; font-size:13px; margin-bottom:24px;'>💡 {advice}</p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Charts Row ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Model Insights</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    # Feature importance
    with c1:
        importances  = model.feature_importances_
        top_idx      = np.argsort(importances)[-10:]
        imp_df = pd.DataFrame({
            'Feature':    [feature_names[i].replace('_', ' ') for i in top_idx],
            'Importance': importances[top_idx]
        }).sort_values('Importance')

        fig1 = px.bar(
            imp_df, x='Importance', y='Feature', orientation='h',
            title='Top 10 Features Driving Churn',
            color='Importance', color_continuous_scale='Bluyl',
            template='plotly_dark'
        )
        fig1.update_layout(
            height=380, showlegend=False,
            plot_bgcolor='#1E2130', paper_bgcolor='#1E2130',
            font=dict(color='#CCC'), coloraxis_showscale=False
        )
        st.plotly_chart(fig1, use_container_width=True)

    # ROC Curve
    with c2:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines', name=f'ROC (AUC = {roc_auc:.3f})',
            line=dict(color='#7B8CDE', width=2.5)
        ))
        fig2.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode='lines', name='Random',
            line=dict(color='#555', width=1, dash='dash')
        ))
        fig2.update_layout(
            title='ROC Curve', height=380,
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            template='plotly_dark',
            plot_bgcolor='#1E2130', paper_bgcolor='#1E2130',
            font=dict(color='#CCC'),
            legend=dict(x=0.6, y=0.1)
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)

    cm = confusion_matrix(y_test, y_pred)
    fig3 = px.imshow(
        cm, text_auto=True,
        labels=dict(x="Predicted", y="Actual"),
        x=['No Churn', 'Churn'], y=['No Churn', 'Churn'],
        color_continuous_scale='Blues',
        title='Confusion Matrix — Test Set',
        template='plotly_dark'
    )
    fig3.update_layout(
        plot_bgcolor='#1E2130', paper_bgcolor='#1E2130',
        font=dict(color='#CCC'), height=340
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
        <div class='footer'>
            Built by <a href='https://www.linkedin.com/in/ansar-kamal-268045330/'
            style='color:#7B8CDE;'>Ansar Kamal</a> ·
            <a href='https://github.com/Haru-bit-code' style='color:#7B8CDE;'>GitHub</a> ·
            Data: IBM Telco Customer Churn Dataset
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
