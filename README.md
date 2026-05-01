# Customer Churn Prediction System

## 🚀 Live Demo → [Click Here](https://customer-churn-prediction-jiunirmyc3djqn9yfhvctb.streamlit.app/)

## 🎯 Business Problem

Customer churn represents a significant revenue leakage for telecom companies. On average, acquiring a new customer costs 5-25x more than retaining an existing one. Without predictive intervention, companies lose high-value customers to competitors without warning.

**Key Challenge:** Identify at-risk customers _before_ they leave, enabling retention teams to deploy targeted interventions.

---

## 💡 Solution

This production-ready machine learning system predicts customer churn risk using advanced predictive analytics:

- **Predictive Model:** XGBoost classifier trained on historical customer data
- **Real-Time Scoring:** Instant churn probability calculation for any customer profile
- **Actionable Insights:** Feature importance visualization showing which factors drive churn decisions
- **Risk Stratification:** Customers categorized as Low/Medium/High risk for targeted retention strategies

---

## 📊 Business Impact

**Revenue Retention Example:**

- Model identifies 100 at-risk customers with 65%+ churn probability
- Retention team targets 80 of these with promotional offers (e.g., $50 discount, service upgrade)
- Assume 25% success rate (20 customers retained)
- Customer Lifetime Value (average): $2,500
- **Total Revenue Saved: $50,000** (vs. $5K in promotional spend)

**Additional Benefits:**

- Reduces customer acquisition costs by prioritizing retention
- Improves customer satisfaction through proactive engagement
- Provides data-driven prioritization for limited retention resources
- Enables personalized retention offers based on churn drivers

---

## 🛠️ Technical Stack

| Component       | Technology                  |
| --------------- | --------------------------- |
| ML Model        | XGBoost (Gradient Boosting) |
| Web Framework   | Streamlit                   |
| Data Processing | Pandas, Scikit-Learn        |
| Visualization   | Plotly                      |
| Languages       | Python 3.8+                 |

---

## 📦 Project Structure

```
churn/
├── app.py                           # Main Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Telco dataset
└── notebooks/
    └── EDA.ipynb                   # Exploratory Data Analysis
```

---

## ⚡ Quick Start

### 1. Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### 2. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd churn

# Install dependencies
pip install -r requirements.txt
```

### 3. Setup Data

Download the Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn) and place it in the `data/` folder:

```
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 4. Run the Application

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

---

## 🎮 Dashboard Features

### Sidebar Inputs

- **Tenure:** Customer relationship length (0-72 months)
- **Monthly Charges:** Monthly service cost ($0-$150)
- **Contract Type:** Month-to-month, One year, Two year
- **Tech Support:** Yes/No

### Main Panel Displays

1. **Churn Probability (%)** – Primary KPI showing predicted churn risk
2. **Risk Level Indicator** – Color-coded risk classification
3. **Model Accuracy** – Test set performance metric
4. **Feature Importance Chart** – Top 10 factors influencing prediction
5. **Model Performance Summary** – ROC-AUC and dataset statistics

---

## 📈 Model Performance

The system outputs comprehensive evaluation metrics during training:

- **Classification Report:** Precision, Recall, F1-Score per class
- **ROC-AUC Score:** Overall model discrimination ability
- **Confusion Matrix:** True Positives, False Positives, etc.

Metrics are logged to console for audit and compliance purposes.

---

## 🔒 Data & Privacy

- All data processing is done locally (no external API calls)
- Model predictions are real-time with no data retention
- Compliant with GDPR and data privacy regulations
- Fully reproducible with fixed random seeds

---

## 🚀 Deployment Options

### Option 1: Streamlit Cloud (Free)

```bash
git push origin main
```

Visit [share.streamlit.io](https://share.streamlit.io) and deploy from GitHub.

### Option 2: Docker (Production)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

### Option 3: Azure App Service

Use Azure Container Registry + Azure App Service for enterprise deployments.

---

## 📝 Model Training Details

**Algorithm:** XGBoost Classification

- **Estimators:** 100 trees
- **Max Depth:** 6
- **Learning Rate:** 0.1
- **Train/Test Split:** 80/20 with stratification
- **Feature Scaling:** StandardScaler for numerical features

**Preprocessing Pipeline:**

1. Handle missing values (forward fill)
2. One-hot encode categorical variables
3. Scale numerical features
4. Train/test split with stratification

---

## 🔧 Customization

### Modify Model Parameters

Edit the `XGBClassifier` parameters in `app.py`:

```python
model = XGBClassifier(
    n_estimators=150,      # Increase for better accuracy (slower)
    max_depth=8,           # Increase for complex patterns
    learning_rate=0.05,    # Decrease for finer tuning
    ...
)
```

### Add New Input Features

Update the sidebar section to include additional customer attributes and map them to feature columns.

### Adjust Risk Thresholds

Modify risk level boundaries:

```python
if churn_prob < 25:     # Change thresholds
    risk_level = "🟢 LOW RISK"
```

---

## 📚 Resources

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-Learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Telco Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)

---

## 🤝 Interview Talking Points

When presenting this project:

1. **Problem Framing:** Emphasize revenue impact, not just ML accuracy
2. **Business Metrics:** "Our model enables retention teams to save $XX in annual revenue"
3. **Production-Ready:** Mention caching, logging, modular design
4. **Scalability:** Discuss how this extends to real-time APIs or batch processing
5. **Data Governance:** Highlight reproducibility, audit trails, compliance

---

## 📧 Support

For issues or questions, refer to:

- Streamlit Docs: https://docs.streamlit.io/
- XGBoost Issues: https://github.com/dmlc/xgboost/issues
- Kaggle Discussion: https://www.kaggle.com/competitions/telco-customer-churn/discussion

---

## 📄 License

This project is provided as-is for educational and commercial use.

---

**Last Updated:** April 2026  
**Maintainer:** Data Science Team
