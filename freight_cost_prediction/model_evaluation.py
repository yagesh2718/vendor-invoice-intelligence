import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
import os

from data_preprocessing import load_and_preprocess_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "data", "inventory.db")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_model.pkl")


def run_evaluation_suite():
    print("============================================================")
    print("            MODEL VALIDATION & DATA LEAKAGE CHECKS          ")
    print("============================================================\n")

    X, y = load_and_preprocess_data(DB_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: Model not found at {MODEL_PATH}. Run train.py first.")
        return

    # Compare train and test performance
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_r2 = r2_score(y_train, train_preds)
    test_r2 = r2_score(y_test, test_preds)

    print(f"[1] Train R² : {train_r2:.4f}")
    print(f"[1] Test  R² : {test_r2:.4f}")

    if train_r2 - test_r2 < 0.05:
        print("No significant overfitting detected.\n")
    else:
        print("Warning: Model may be overfitting.\n")

    # Validate stability across chronological splits
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X, y, cv=tscv, scoring="r2")

    print("[2] TimeSeries Cross Validation R² Scores:")
    print(cv_scores)
    print(f"Average R² : {cv_scores.mean():.4f}")
    print(f"Std Dev    : {cv_scores.std():.4f}")

    if cv_scores.std() < 0.05:
        print("Model is stable across different time splits.\n")
    else:
        print("Warning: High variance across time splits.\n")

    # Inspect feature relationships
    corr_matrix = pd.concat([X, y], axis=1).corr()

    print("[3] Feature Correlation with Freight")
    print(
        corr_matrix["Freight"]
        .drop("Freight")
        .sort_values(ascending=False),
        "\n",
    )

    if hasattr(model, "coef_"):
        coef_df = pd.DataFrame(
            {
                "Feature": X.columns,
                "Coefficient": model.coef_,
            }
        )

        print("[4] Linear Regression Coefficients")
        print(
            coef_df.sort_values(
                by="Coefficient",
                ascending=False,
            ),
            "\n",
        )

        # Derived features can increase multicollinearity
        print("[5] Duplicate / Derived Feature Check")
        print("Unit_Value = Dollars / Quantity")
        print(
            "This feature is derived from existing variables and may increase multicollinearity.\n"
        )

    # Estimate feature importance using permutation
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
    )

    print("[6] Permutation Importance (Drop in R² when feature is shuffled)")
    for i in result.importances_mean.argsort()[::-1]:
        print(f"{X.columns[i]:<15}: {result.importances_mean[i]:.4f}")

    print("\nValidation Complete.")


if __name__ == "__main__":
    run_evaluation_suite()