import joblib
import pandas as pd
import os
import warnings

warnings.filterwarnings('ignore')

# Resolve project paths dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "risk_rf_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "risk_scaler.pkl")

# Feature order must match the training pipeline
FEATURE_COLS = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "days_po_to_invoice",
    "total_item_quantity"
]

def predict_invoice_flag(input_data: dict, threshold: float = 0.30) -> pd.DataFrame:
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Model or Scaler not found in the models directory.")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    input_df = pd.DataFrame(input_data)

    # Add any missing features with default values
    for col in FEATURE_COLS:
        if col not in input_df.columns:
            input_df[col] = 0

    # Apply the same scaling used during training
    X_scaled = scaler.transform(input_df[FEATURE_COLS])

    # Predict invoice risk using the configured business threshold
    risk_probabilities = model.predict_proba(X_scaled)[:, 1]

    input_df['Risk_Probability'] = (risk_probabilities * 100).round(1).astype(str) + '%'
    input_df['Predicted_Flag'] = (risk_probabilities >= threshold).astype(int)
    input_df['Action'] = input_df['Predicted_Flag'].apply(
        lambda x: "MANUAL REVIEW" if x == 1 else "AUTO-APPROVE"
    )

    return input_df

if __name__ == "__main__":
    # Sample invoices for a quick prediction test
    sample_data = {
        "invoice_quantity": [150, 5000],
        "invoice_dollars": [1400.50, 85000.00],
        "Freight": [12.50, 450.00],
        "days_po_to_invoice": [14, 45],
        "total_item_quantity": [150, 4100]
    }

    results = predict_invoice_flag(sample_data, threshold=0.30)
    print("\n--- Invoice Flag Predictions ---")
    print(results[['invoice_dollars', 'Risk_Probability', 'Action']])