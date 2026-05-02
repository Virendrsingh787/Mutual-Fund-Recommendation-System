import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data.load_data import load_data
from data.preprocess import preprocess_data
from features.features import create_features
from model.train import create_target, train_model, save_artifacts


def run_pipeline():

    print("🚀 Starting Full ML Pipeline...\n")

    # 1. Load
    df = load_data("data/india_mf_realistic_dataset.csv")

    # 2. Preprocess
    df, df_model, fund_names = preprocess_data(df)

    # 3. Features
    df = create_features(df)

    # 4. Target
    df = create_target(df)

    print("Target assigned correctly")
    
    # 5. Save processed data
    os.makedirs("data", exist_ok=True)

    df.to_csv("data/processed_data.csv", index=False)

    print("✅ Processed data saved")

    # 6. Train
    model, feature_names = train_model(df)

    # 7. Save model
    save_artifacts(model, feature_names)

    print("\n🎯 Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_pipeline()