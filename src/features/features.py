import pandas as pd


def create_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create core financial engineered features
    """

    # Risk-adjusted return (avoid division by zero)
    df['risk_adjusted_return'] = df['return_3y'] / (df['risk_encoded'] + 1)

    # Stability score (consistency of returns)
    df['stability_score'] = df['return_5y'] - df['return_1y']

    # Cost effectiveness (return vs exit load)
    df['cost_effectiveness'] = df['return_3y'] - df['exit_load']

    # Equity to debt ratio (avoid division by zero)
    df['equity_debt_ratio'] = df['equity_pct'] / (df['debt_pct'] + 1)

    return df


def handle_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace inf / -inf values that may arise from divisions
    """

    df.replace([float('inf'), float('-inf')], 0, inplace=True)

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline
    """

    df = create_financial_ratios(df)
    df = handle_infinite_values(df)

    print("✅ Feature engineering completed")

    return df