import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_and_preprocess_classification_data

import os

# Get the absolute path of the directory two levels up (the project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dynamically construct the path to the database
DB_PATH = os.path.join(BASE_DIR, "data", "inventory.db")
MODEL_DIR = os.path.join(BASE_DIR, "models")

def train_and_save_classifier():
    # Load the preprocessed training data
    X, y = load_and_preprocess_classification_data(DB_PATH)
    
    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Fit the scaler on the training data and save it for inference
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'risk_scaler.pkl'))
    
    # Train the Random Forest classifier
    print("\n[*] Training Optimized Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=1,
        min_samples_split=5,
        criterion='entropy',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    
    # Save the trained model
    joblib.dump(rf_model, os.path.join(MODEL_DIR, 'risk_rf_model.pkl'))
    print(f"✅ Classifier and Scaler successfully saved to '{MODEL_DIR}/' directory.")

if __name__ == "__main__":
    train_and_save_classifier()