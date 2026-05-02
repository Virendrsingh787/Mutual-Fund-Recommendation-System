import joblib
import os

from .user_profile import get_user_profile   # ✅ FIXED import


# -----------------------------
# LOAD MODEL
# -----------------------------
from pathlib import Path
import joblib

# -----------------------------
# LOAD MODEL
# -----------------------------
def load_model():

    BASE_DIR = Path(__file__).resolve().parent.parent.parent

    model_path = BASE_DIR / "scripts" / "model" / "mutual_fund_model.pkl"

    return joblib.load(model_path)


# -----------------------------
# FEATURES (must match training)
# -----------------------------
FEATURES = [
    'risk_adjusted_return',
    'stability_score',
    'cost_effectiveness',
    'equity_debt_ratio',
    'equity_pct',
    'debt_pct',
    'rating',
    'pe',
    'pb',
    'ytm',
    'avg_maturity',
    'risk_encoded'
]


# -----------------------------
# RECOMMENDATION FUNCTION
# -----------------------------
def recommend_top5(df, age, income, horizon, investment_amount):

    model = load_model()

    risk, style, horizon_score, capacity = get_user_profile(
        age, income, horizon, investment_amount
    )

    data = df.copy()

    # ---------------- FILTERING ---------------- #

    # Risk
    data = data[data['risk_encoded'] == risk]
    if len(data) == 0:
        data = df.copy()

    # Style
    if style == 2:
        data = data[data['equity_pct'] > 60]
    elif style == 0:
        data = data[data['debt_pct'] > 60]

    # Horizon
    if horizon_score == 2:
        data = data[data['equity_pct'] > 60]
    elif horizon_score == 0:
        data = data[data['debt_pct'] > 60]

    # Investment
    data = data[data['min_investment'] <= investment_amount]
    if len(data) == 0:
        data = df.copy()

    # ---------------- ML RANKING ---------------- #

    data['predicted_score'] = model.predict(data[FEATURES])

    top5 = data.sort_values(
        by='predicted_score', ascending=False
    ).head(5)

    return top5[['fund_name', 'predicted_score', 'return_3y', 'risk_encoded']]