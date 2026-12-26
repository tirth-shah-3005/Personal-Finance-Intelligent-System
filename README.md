# 💎 FINORA – Personal Finance Intelligent System

<p align="center">

  **Your Money. Your Intelligence.**

  A personal finance management and analytics app built with Python and Streamlit.

</p>

---

## 📌 Project Overview

FINORA is a personal finance management and analytics system that uses data analysis and machine learning to turn transaction data into insights.

Managing personal finances manually can make it difficult to understand spending habits, identify unusual expenses, maintain budgets, and plan future financial activities.

FINORA addresses these challenges through an interactive platform that combines personal finance management, exploratory data analysis, predictive analytics, rule-based budget suggestions, and anomaly detection.

The application provides two dedicated workspaces:

- **Dataset Intelligence:** Analyzes financial datasets to discover spending patterns, identify unusual transactions, and generate predictive insights.
- **My Personal Finance:** Enables users to manage their personal income and expenses, monitor budgets, track transactions, and understand their financial behavior.

## 🎯 Project Objectives

- Analyze financial transactions using Data Science.
- Understand spending patterns and category-wise expenses.
- Identify important financial trends.
- Detect unusual financial transactions using Machine Learning.
- Forecast future monthly expenses.
- Generate budget recommendations.
- Provide interactive financial dashboards.
- Maintain separate financial records for individual users.
- Transform raw financial data into actionable insights.

## ✨ Key Features

### 1. Dataset Intelligence

- Financial dataset exploration and analysis.
- Data cleaning and preprocessing.
- Missing-value and data-quality analysis.
- Category-wise expense analysis.
- Monthly spending trend visualization.
- Income and expense analysis.
- Interactive financial visualizations.

### 2. Personal Finance Management

- User registration and authentication.
- Personal income and expense tracking.
- Add and manage financial transactions.
- Transaction history.
- Category-wise financial summaries.
- Personal financial dashboard.
- Individual user data storage.
- Daily, weekly, monthly and yearly expense comparison.
- Month-wise and year-wise comparison.
- Financial health score with bonus and penalty points.
- Money lessons based on well-known investors.
- Budget planner, savings tracker and spending alerts.
- Account backup, restore and PDF summary.

### 3. Machine Learning and Predictive Analytics

**Expense Forecasting**
- Monthly expense forecasting.
- Random Forest Regression.
- Linear Regression.
- Naive forecasting baseline.
- Historical spending-based predictions.

**Anomaly Detection**
- Isolation Forest-based unusual transaction detection.
- Flags unusual transaction amounts for review (not proof of fraud).
- Anomaly analysis and visualization.

**Budget Recommendations**
- Personalized budget suggestions.
- Historical spending-based budget calculations.
- Budget monitoring and expense comparison.

### 4. Financial Insights and Reporting

- Category-wise expense reports.
- Monthly financial trends.
- Spending consistency analysis.
- Personal financial health indicators.
- Budget alerts.
- Financial report generation and exports.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| PDF Generation | ReportLab |
| Model Serialization | Joblib |
| Database | SQLite |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 🤖 Machine Learning Models

FINORA incorporates machine learning techniques for financial forecasting and anomaly detection.

| Application | Algorithm |
|---|---|
| Monthly Expense Forecasting | Random Forest Regression |
| Expense Forecasting Comparison | Linear Regression |
| Baseline Forecasting | Naive Forecasting |
| Unusual Transaction Detection | Isolation Forest |

### Forecasting Model Evaluation

The forecasting models were evaluated using a chronological training and testing split to preserve the time-series order.

- **Training records:** 2,040
- **Testing records:** 533
- **Test period starts:** April 2024

| Model | MAE (₹) | RMSE (₹) | R² |
|---|---:|---:|---:|
| Random Forest | **9,745.86** | **13,953.54** | **-0.003** |
| Linear Regression | 9,753.82 | 13,976.43 | -0.006 |
| Naive Baseline | 13,302.95 | 19,823.31 | -1.02 |

Random Forest achieved the lowest MAE and RMSE, improving MAE by approximately 26.7% compared with the naive baseline. However, the near-zero, slightly negative R² indicates limited predictive explanatory power. Therefore, the forecasting results should be interpreted with caution.

**Evaluation Insight:**

Random Forest had the lowest Mean Absolute Error, about 27% below the naive baseline (previous month's value).

However, R² is slightly below zero, so the models do no better than predicting the test-set average. The synthetic dataset shows little predictable pattern, and the forecasts should be treated as experimental.

## 📊 Dataset and Analysis

FINORA's dataset analytics workflow uses the **BudgetWise Personal Finance Dataset**.

**Dataset Source:** [BudgetWise – Kaggle](https://www.kaggle.com/datasets/mohammedarfathr/budgetwise-personal-finance-dataset)

### Dataset Processing

The analytical workflow includes:

1. Data loading and exploration.
2. Column normalization.
3. Duplicate removal.
4. Date and currency processing (amounts without a symbol are assumed to be INR; `$` amounts are excluded).
5. Missing-value handling.
6. Data-quality validation.
7. Keyword-based transaction categorization.
8. Financial data filtering.
9. Exploratory Data Analysis.
10. Machine Learning model development.
11. Model evaluation.
12. Report generation and export.

### Dataset Analysis Summary

| Metric | Result |
|---|---:|
| Original Dataset Records | 15,900 |
| Cleaned Dataset Records | 14,201 |
| Valid INR Expense Transactions | 11,161 |
| Users Represented | 150 |
| Supervised Forecasting Records | 2,573 |
| Users with Next-Month Forecasts | 94 |
| Unusual Transactions Detected | 333 |

*These figures represent the completed dataset analysis workflow.*

## 🏗️ Project Structure

```text
Personal-Finance-Intelligent-System/
│
├── app.py
├── personal_finance_analysis.ipynb
├── README.md
├── .gitignore
│
├── models/
│   ├── anomaly_detection_model.pkl
│   └── monthly_forecast_model.pkl
│
└── reports/
    ├── category_expenses.csv
    ├── data_quality_summary.csv
    ├── forecast_model_evaluation.csv
    └── overall_monthly_expenses.csv
```

**File Description**

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `personal_finance_analysis.ipynb` | Data preprocessing, EDA, model training and evaluation |
| `models/` | Trained Machine Learning models |
| `reports/` | Generated analytical summary reports |
| `.gitignore` | Excludes local databases, datasets, and other unnecessary files |

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/tirth-shah-3005/Personal-Finance-Intelligent-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Personal-Finance-Intelligent-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly joblib reportlab jupyter
```

### 5. Generate the Dataset Files

Download the dataset (see Dataset Setup below), then run all cells in `personal_finance_analysis.ipynb`. This creates `reports/cleaned_transactions.csv` and the model files used by the Dataset Intelligence workspace.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

### Dataset Setup

The original Kaggle dataset is not included in this repository.

Download the dataset from the source linked above and place the required CSV file in the project root as `budgetwise_finance_dataset.csv`.

The local dataset is excluded from GitHub through `.gitignore`.

## 🔐 Data Privacy and Security

FINORA uses SQLite for local database storage and maintains separate user financial records.

Security-related implementation includes:

- Password hashing using PBKDF2-HMAC-SHA256.
- Individual user database storage.
- Separation of dataset analytics and personal financial records.
- Local database files excluded from version control.
- Sensitive transaction-level reports excluded from the public repository.

**Note:** This repository does not contain the application's local user databases or original transaction-level dataset.

## ⚠️ Limitations

- The dataset is synthetic, so results do not describe real people.
- Forecasts have very little predictive power.
- Transaction notes often do not match their categories.
- The health score is an illustrative rule, not a financial rating.
- SQLite files are not encrypted; this is a local prototype.

## 🚀 Future Enhancements

- Improve forecasting accuracy through advanced feature engineering.
- Explore additional time-series forecasting algorithms.
- Introduce more personalized financial recommendations.
- Enhance financial health analysis.
- Develop advanced interactive visualizations.
- Integrate additional financial data sources.
- Expand financial insights using intelligent recommendation techniques.

## 🎓 Project Significance

FINORA demonstrates the practical application of:

- Data Science and Exploratory Data Analysis.
- Machine Learning model development and evaluation.
- Financial data preprocessing.
- Predictive analytics.
- Anomaly detection.
- Interactive application development.
- Database management and user authentication.
- End-to-end development of a data-driven application.

The project brings together Data Science, Machine Learning, and application development to explore how intelligent systems can support better personal financial management.

## 👨‍💻 Developer

**Tirth Shah**

B.Tech – Artificial Intelligence and Machine Learning

Symbiosis Institute of Technology, Pune

**GitHub:** [tirth-shah-3005](https://github.com/tirth-shah-3005)

---

<p align="center">

  **FINORA – Your Money. Your Intelligence. 💎**

  *Turning Financial Data into Meaningful Insights.*

</p>