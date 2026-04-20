# Setup & Installation Guide

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- Git (for version control)

## Quick Start (5 minutes)

### Step 1: Clone or Navigate to Project

```bash
cd path/to/churn
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset

- Download from Kaggle: https://www.kaggle.com/blastchar/telco-customer-churn
- Save as: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

### Step 5: Run the App

```bash
streamlit run app.py
```

The dashboard opens at: `http://localhost:8501`

---

## Git Setup (For GitHub Upload)

### Initialize Repository

```bash
git init
git add .
git commit -m "MVP: Churn Prediction system with XGBoost and Streamlit"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/churn.git
git push -u origin main
```

### Push Updates

```bash
git add .
git commit -m "Your commit message"
git push
```

---

## Project Structure

```
churn/
├── app.py                           # Main Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── .gitignore                       # Git ignore rules
├── SETUP.md                         # This file
├── data/
│   ├── README.md                   # Data download instructions
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # (Add dataset here)
└── notebooks/
    └── EDA.ipynb                   # Exploratory Data Analysis
```

---

## Features Overview

### Model Training

- **Algorithm:** XGBoost Classifier
- **Train/Test Split:** 80/20 with stratification
- **Preprocessing:** One-hot encoding, standard scaling
- **Caching:** Using `st.cache_data` for performance

### Dashboard Inputs

1. **Tenure** (0-72 months)
2. **Monthly Charges** ($0-$150)
3. **Contract Type** (Month-to-month, 1yr, 2yr)
4. **Tech Support** (Yes/No)

### Dashboard Outputs

1. **Churn Probability (%)** - Large KPI metric
2. **Risk Level** - Color-coded indicator (Low/Medium/High)
3. **Feature Importance Chart** - Top 10 drivers
4. **Model Performance** - Accuracy & ROC-AUC metrics

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named..."

**Solution:** Activate virtual environment and reinstall dependencies

```bash
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Issue: Dataset not found

**Solution:** Ensure file exists at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

### Issue: Port 8501 already in use

**Solution:** Run on different port

```bash
streamlit run app.py --server.port 8502
```

### Issue: Streamlit not found

**Solution:** Install Streamlit specifically

```bash
pip install streamlit==1.28.1
```

---

## Deployment Options

### Option 1: Streamlit Cloud (Free)

1. Push code to GitHub
2. Go to: https://share.streamlit.io
3. Deploy directly from GitHub repository

### Option 2: Local Server (Development)

```bash
streamlit run app.py
```

### Option 3: Docker (Production)

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

Build and run:

```bash
docker build -t churn-app .
docker run -p 8501:8501 churn-app
```

### Option 4: Azure App Service

Deploy using Azure CLI or Portal with appropriate container settings.

---

## Performance Tips

1. **First run:** Model training takes ~30 seconds (cached afterwards)
2. **Caching:** Dashboard predictions are instant after initial load
3. **Data:** Works efficiently with 7,000+ customer records
4. **Scaling:** Code supports batch predictions for larger datasets

---

## Next Steps for Production

1. **Add Authentication:** Use Streamlit Secrets for API keys
2. **Database Integration:** Connect to customer database
3. **Monitoring:** Add Application Insights or CloudWatch
4. **Batch Predictions:** Script for predicting entire customer base
5. **A/B Testing:** Track retention offer effectiveness
6. **Model Retraining:** Automate monthly model updates

---

## Contact & Support

For issues or improvements, refer to:

- Streamlit Docs: https://docs.streamlit.io/
- XGBoost Docs: https://xgboost.readthedocs.io/
- Python Docs: https://docs.python.org/3/

Happy predicting! 🎯
