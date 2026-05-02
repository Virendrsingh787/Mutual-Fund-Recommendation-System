
# 📊 Mutual Fund Recommendation System

## 🚀 Project Overview

This project is a Machine Learning-based Mutual Fund Recommendation System that provides personalized mutual fund suggestions according to an investor’s:

* Age
* Income
* Investment Horizon
* Investment Amount

The system uses:

* Investor profiling
* Feature engineering
* XGBoost Machine Learning model
* Personalized filtering
* Streamlit web application

The recommendation engine suggests Top 5 mutual funds based on user profile and predicted performance score.

---

# 🎯 Problem Statement

Investors often struggle to choose suitable mutual funds according to:

* risk appetite
* financial capacity
* investment goals
* market performance

This project solves the problem by combining:

* rule-based investor profiling
* machine learning-based ranking

for intelligent and personalized recommendations.

---

# 🧠 Key Features

✅ Personalized mutual fund recommendations

✅ Investor risk profiling

✅ ML-based mutual fund ranking

✅ Top 5 fund suggestions

✅ Financial feature engineering

✅ Streamlit interactive web application

✅ XGBoost regression model

✅ GitHub portfolio-ready project

---

# 🏗️ Project Architecture

```text
User Input
    ↓
Investor Profiling
    ↓
Mutual Fund Filtering
    ↓
Feature Engineering
    ↓
XGBoost Prediction
    ↓
Top 5 Recommendations
```

---

# 📂 Project Structure

```text
Mutual Fund/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── india_mf_realistic_dataset.csv
│   └── processed_data.csv
│
├── notebook/
│   └── note.ipynb
│
├── scripts/
│   ├── train.py
│   └── model/
│       ├── mutual_fund_model.pkl
│       └── features.pkl
│
├── src/
│   └── model/
│       ├── recommand.py
│       └── user_profile.py
```

---

# 📊 Dataset Features

The dataset contains important financial attributes such as:

| Feature              | Description                          |
| -------------------- | ------------------------------------ |
| risk_adjusted_return | Return generated relative to risk    |
| stability_score      | Consistency of performance           |
| cost_effectiveness   | Return efficiency based on cost      |
| equity_debt_ratio    | Equity vs debt allocation            |
| equity_pct           | Equity investment percentage         |
| debt_pct             | Debt investment percentage           |
| rating               | Mutual fund rating                   |
| pe                   | Price-to-Earnings Ratio              |
| pb                   | Price-to-Book Ratio                  |
| ytm                  | Yield to Maturity                    |
| avg_maturity         | Average maturity of debt instruments |
| risk_encoded         | Numerical risk category              |

---

# ⚙️ Feature Engineering

Feature engineering transforms raw financial data into meaningful ML features.

Examples:

```python
risk_adjusted_return
stability_score
cost_effectiveness
equity_debt_ratio
```

These engineered features improve model learning and prediction quality.

---

# 🤖 Machine Learning Model

The project uses:

## XGBoost Regressor

Reason for choosing XGBoost:

* High accuracy
* Handles complex relationships
* Prevents overfitting
* Works well on structured financial data
* Strong performance in regression problems

---

# 🎯 Target Variable

The target score is created using weighted historical returns.

```python
Target = (
    0.6 * return_3y +
    0.2 * return_5y +
    0.2 * return_1y
)
```

Higher weight is given to 3-year returns because they better represent medium-term consistency.

---

# 📈 Model Evaluation

The model is evaluated using:

* R2 Score
* RMSE
* Cross Validation

## Metrics Used

### R2 Score

Measures how well the model explains variance in the target variable.

### RMSE

Measures average prediction error.

### Cross Validation

Improves reliability and reduces overfitting.

---

# 👤 Investor Profiling Logic

The system creates investor profiles using:

* age
* income
* investment horizon
* investment amount

The profiling module calculates:

* risk appetite
* investment style
* investment capacity
* horizon category

Example:

* Young investors → aggressive equity funds
* Senior investors → conservative debt funds

---

# 🔥 Recommendation Workflow

## Step 1 — User Input

User enters:

* age
* income
* investment horizon
* investment amount

## Step 2 — Investor Profiling

System determines:

* risk category
* investment style
* horizon score

## Step 3 — Fund Filtering

Funds are filtered according to:

* risk level
* equity/debt allocation
* minimum investment

## Step 4 — ML Prediction

XGBoost predicts mutual fund performance score.

## Step 5 — Ranking

Top 5 funds are selected using predicted score.

---

# 🖥️ Streamlit Application

The project is deployed using Streamlit.

Features:

* Interactive UI
* User-friendly inputs
* Real-time recommendations
* Dynamic prediction output

Run application:

```bash
streamlit run app.py
```

---

# 🛠️ Technologies Used

| Technology   | Purpose                |
| ------------ | ---------------------- |
| Python       | Core programming       |
| Pandas       | Data processing        |
| NumPy        | Numerical operations   |
| Scikit-learn | ML utilities           |
| XGBoost      | Machine learning model |
| Streamlit    | Web application        |
| Joblib       | Model serialization    |
| Git & GitHub | Version control        |

---

# 📦 Installation

## Clone Repository

```bash
git clone https://github.com/Virendrsingh787/Mutual-Fund-Recommendation-System.git
```

## Move into project folder

```bash
cd Mutual-Fund-Recommendation-System
```

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run application

```bash
streamlit run app.py
```

---

# 📌 Future Improvements

* Real-time NAV integration
* Live market data APIs
* Advanced portfolio optimization
* Deep learning recommendation engine
* Risk simulation dashboard
* Power BI analytics dashboard

---

# 💡 Interview Highlights

This project demonstrates:

* End-to-end ML pipeline
* Recommendation systems
* Financial analytics
* Feature engineering
* Investor profiling
* Streamlit deployment
* GitHub project management
* XGBoost implementation
---------------
# 👨‍💻 Author

## Virendra Singh

Machine Learning & Data Science Enthusiast

GitHub:
[https://github.com/Virendrsingh787](https://github.com/Virendrsingh787)
