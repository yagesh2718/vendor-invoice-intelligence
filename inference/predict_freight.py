import joblib
import pandas as pd
import os
import warnings

warnings.filterwarnings('ignore')

# Resolve project paths dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load the trained regression model
MODEL_PATH = os.path.join(BASE_DIR, "models", "ensemble_model.pkl")

# Feature order must match the training pipeline
FEATURE_COLS = [
    'Dollars',
    'Quantity',
    'LeadTime_Days',
    'InvoiceMonth',
    'Unit_Value'
]

def predict_freight_cost(input_data: dict) -> pd.DataFrame:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame(input_data)

    # Compute Unit_Value if it is missing from the input
    if 'Unit_Value' not in df.columns and 'Dollars' in df.columns and 'Quantity' in df.columns:
        df['Unit_Value'] = df['Dollars'] / df['Quantity']

    # Add any missing features with default values
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    # Arrange features in the expected order
    X = df[FEATURE_COLS]

    # Generate freight cost predictions
    df['Predicted_Freight_Amt'] = model.predict(X).round(2)
    return df

if __name__ == "__main__":
    # Sample input for a quick prediction test
    sample_data = {
        "Dollars": [18500, 9000],
        "Quantity": [150, 80],
        "LeadTime_Days": [14, 7],
        "InvoiceMonth": [1, 12]
    }

    results = predict_freight_cost(sample_data)
    print("\n--- Freight Cost Predictions ---")
    print(results[['Dollars', 'Quantity', 'Predicted_Freight_Amt']])