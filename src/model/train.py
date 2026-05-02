import os
import pandas as pd
import joblib
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import KFold,train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error                


# -----------------------------
# FEATURES USED IN MODEL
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
# TARGET CREATION
# -----------------------------
def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create weighted return target
    """
    df['target'] = (
        0.6 * df['return_3y'] +
        0.2 * df['return_5y'] +
        0.2 * df['return_1y']
    )
    return df


# -----------------------------
# TRAIN MODEL
# -----------------------------
def train_model(df: pd.DataFrame):
    """
    Train XGBoost model with proper evaluation
    """

    X = df[FEATURES]
    y = df['target']

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n📊 Model Performance")
    print("----------------------")
    print(f"✅ R2 Score : {r2:.4f}")
    print(f"✅ RMSE     : {rmse:.4f}")

    # Cross Validation (more reliable)
    cv = KFold(n_splits=10, shuffle=True, random_state=42)

    scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
    print(f"✅ CV R2 (mean): {scores.mean():.4f}")

    return model, X.columns


# -----------------------------
# SAVE MODEL
# -----------------------------
def save_artifacts(model, feature_names):
    """
    Save model and feature list
    """

    os.makedirs("model", exist_ok=True)

    joblib.dump(model, "model/mutual_fund_model.pkl")
    joblib.dump(list(feature_names), "model/features.pkl")

    print("\n💾 Model & features saved in /model folder")


# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":

    print("🚀 Starting Training Pipeline...")

    # Load processed data
    df = pd.read_csv("data/processed_data.csv")

    # Create target
    df = create_target(df)

    # Train model
    model, feature_names = train_model(df)

    # Save model
    save_artifacts(model, feature_names)

    print("\n🎯 Training Completed Successfully!")