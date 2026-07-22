import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor

# Import the function from our custom preprocessing script
from data_preprocessing import load_and_preprocess_data

# Configuration
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "data", "inventory.db")
MODEL_DIR = os.path.join(BASE_DIR, "models")

def train_and_save_models():
    #  Get preprocessed data
    X, y = load_and_preprocess_data(DB_PATH)
    
    #  Chronological Split (shuffle=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    print("\n--- Starting Model Training ---")
    
    #  Train Linear Regression (which performed exceptionally well)
    print("[*] Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    #  Tune Random Forest
    print("[*] Tuning Random Forest...")
    rf_grid = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid={'n_estimators': [50, 100], 'max_depth': [4, 6, 8], 'min_samples_split': [2, 5]},
        cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)
    
    #  Tune Gradient Boosting
    print("[*] Tuning Gradient Boosting...")
    gb_grid = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=42),
        param_grid={'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]},
        cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    gb_grid.fit(X_train, y_train)
    
    #  Train Meta-Ensemble
    print("[*] Training Final Voting Regressor...")
    ensemble_model = VotingRegressor(
        estimators=[
            ('linear_regression', lr_model),
            ('random_forest', rf_grid.best_estimator_),
            ('gradient_boosting', gb_grid.best_estimator_)
        ]
    )
    ensemble_model.fit(X_train, y_train)
    
    # Save Models
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(lr_model, os.path.join(MODEL_DIR, 'linear_model.pkl'))
    joblib.dump(ensemble_model, os.path.join(MODEL_DIR, 'ensemble_model.pkl'))
    
    print(f"\n Models successfully trained and saved to '{MODEL_DIR}/' directory.")

if __name__ == "__main__":
    train_and_save_models()