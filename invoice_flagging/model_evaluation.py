import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from data_preprocessing import load_and_preprocess_classification_data

import os

# Get the absolute path of the directory two levels up (the project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dynamically construct the path to the database
DB_PATH = os.path.join(BASE_DIR, "data", "inventory.db")
MODEL_PATH = os.path.join(BASE_DIR, "models", "risk_rf_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "risk_scaler.pkl")

def run_risk_evaluation():
    print("============================================================")
    print("             INVOICE RISK FLAGGING EVALUATION               ")
    print("============================================================\n")
    
    # Load the evaluation dataset
    X, y = load_and_preprocess_classification_data(DB_PATH)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Load the trained model and scaler
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError:
        print("Error: Model or Scaler not found. Run train.py first.")
        return

    # Apply the same feature scaling used during training
    X_test_scaled = scaler.transform(X_test)
    
    # Predict using the business-defined decision threshold
    print("[*] Applying Business-Optimized Threshold (0.30)")
    custom_threshold = 0.30
    
    # Get prediction probabilities for the positive class
    y_probs = model.predict_proba(X_test_scaled)[:, 1]
    
    # Convert probabilities into binary predictions
    y_custom_preds = (y_probs >= custom_threshold).astype(int)
    
    # Display evaluation metrics
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_custom_preds))
    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_custom_preds))
    print("\nEvaluation Complete.")

if __name__ == "__main__":
    run_risk_evaluation()