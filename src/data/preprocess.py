import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values based on fund type logic
    """

    # Fill equity-related metrics
    df['pe'] = df['pe'].fillna(df['pe'].median())
    df['pb'] = df['pb'].fillna(df['pb'].median())

    # Fill debt-related metrics
    df['average_maturity'] = df['average_maturity'].fillna(0)
    df['yield_to_maturity'] = df['yield_to_maturity'].fillna(0)

    return df


def explode_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode list columns into rows
    """

    df = df.explode([
        'name_of_the_fund_lst',
        'aum_funds_individual_lst',
        'nav_funds_individual_lst',
        'Exit_Load_lst',
        'rating_of_funds_individual_lst',
        'minimum_funds_individual_lst'
    ])

    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns to structured format
    """

    df.columns = [
        'fund_name', 'aum', 'nav', 'exit_load', 'rating', 'min_investment',
        'pe', 'pb', 'debt_pct', 'equity_pct',
        'avg_maturity', 'ytm',
        'fund_name_dup', 'risk', 'fund_type',
        'return_1y', 'return_3y', 'return_5y', 'link'
    ]

    return df


def convert_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to numeric
    """

    cols = ['pe', 'pb']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features
    """

    # One-hot encoding
    df = pd.get_dummies(df, columns=['fund_type'])

    # Risk encoding
    risk_mapping = {
        'Low': 0,
        'Moderately Low': 1,
        'Moderate': 2,
        'Moderately High': 3,
        'High': 4,
        'Very High': 5
    }

    df['risk_encoded'] = df['risk'].map(risk_mapping)

    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scale selected features
    """

    scaler = StandardScaler()
    cols = ['pe', 'pb']

    df[cols] = scaler.fit_transform(df[cols])

    return df


def clean_financial_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean AUM and Exit Load columns
    """

    # Clean AUM
    df['aum'] = (
        df['aum']
        .astype(str)
        .str.replace('₹', '', regex=False)
        .str.replace('Cr', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float)
    )

    # Clean Exit Load
    df['exit_load'] = (
        df['exit_load']
        .astype(str)
        .str.extract(r'(\d+\.?\d*)')[0]
        .astype(float)
    )

    return df


def drop_unused_columns(df: pd.DataFrame):
    """
    Drop unnecessary columns and prepare model data
    """

    df.drop(columns=['fund_name_dup'], inplace=True)

    fund_names = df['fund_name']

    df_model = df.drop(columns=['fund_name'])

    df.drop(columns=['link'], inplace=True)
    df.drop(columns=['risk'], inplace=True)

    return df, df_model, fund_names


def preprocess_data(df: pd.DataFrame):
    """
    Full preprocessing pipeline
    """

    df = clean_missing_values(df)
    df = explode_columns(df)
    df = rename_columns(df)
    df = convert_numeric(df)
    df = encode_features(df)
    df = scale_features(df)
    df = clean_financial_columns(df)

    df, df_model, fund_names = drop_unused_columns(df)

    print("✅ Preprocessing completed successfully")

    return df, df_model, fund_names