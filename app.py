import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
from pathlib import Path

from src.model.recommand import recommend_top5

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Mutual Fund Recommendation System",
    layout="centered"
)

# -----------------------------
# TITLE
# -----------------------------
st.title("📈 Mutual Fund Recommendation System")

st.write(
    "Enter your investment details and get Top 5 Mutual Fund Recommendations"
)

# -----------------------------
# USER INPUTS
# -----------------------------
age = st.number_input(
    "Enter Your Age",
    min_value=18,
    max_value=100,
    value=25
)

income = st.number_input(
    "Enter Annual Income (₹)",
    min_value=100000,
    value=500000,
    step=50000
)

horizon = st.number_input(
    "Investment Horizon (Years)",
    min_value=1,
    max_value=30,
    value=5
)

investment_amount = st.number_input(
    "Investment Amount (₹)",
    min_value=1000,
    value=50000,
    step=1000
)

# -----------------------------
# LOAD DATASET
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

data_path = BASE_DIR / "scripts" / "data" / "processed_data.csv"

df = pd.read_csv(data_path)

# -----------------------------
# BUTTON
# -----------------------------
if st.button("Get Top 5 Recommendations"):

    try:

        # Get recommendations
        top5 = recommend_top5(
            df=df,
            age=age,
            income=income,
            horizon=horizon,
            investment_amount=investment_amount
        )

        # Display Result
        st.subheader("🏆 Recommended Mutual Funds")

        st.dataframe(
            top5.reset_index(drop=True),
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Error: {e}")