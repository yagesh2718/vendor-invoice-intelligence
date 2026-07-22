import pandas as pd
import numpy as np
import sqlite3
import warnings
import os

warnings.filterwarnings("ignore")


def load_and_preprocess_data(db_path: str):
    print("--- Loading and Preprocessing Data ---")

    with sqlite3.connect(db_path) as conn:
        vendor_df = pd.read_sql_query(
            "SELECT * FROM vendor_invoice", conn
        )

    vendor_df.dropna(subset=["Freight"], inplace=True)
    vendor_df = vendor_df[vendor_df["Quantity"] > 0]
    vendor_df.drop_duplicates(inplace=True)

    vendor_df["InvoiceDate"] = pd.to_datetime(vendor_df["InvoiceDate"])
    vendor_df["PODate"] = pd.to_datetime(vendor_df["PODate"])

    vendor_df["LeadTime_Days"] = (
        vendor_df["InvoiceDate"] - vendor_df["PODate"]
    ).dt.days
    vendor_df["InvoiceMonth"] = vendor_df["InvoiceDate"].dt.month
    vendor_df["Unit_Value"] = (
        vendor_df["Dollars"] / vendor_df["Quantity"]
    )

    vendor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    vendor_df.dropna(
        subset=["LeadTime_Days", "Unit_Value"],
        inplace=True,
    )

    vendor_df = vendor_df.sort_values(by="InvoiceDate")

    features = [
        "Dollars",
        "Quantity",
        "LeadTime_Days",
        "InvoiceMonth",
        "Unit_Value",
    ]

    X = vendor_df[features]
    y = vendor_df["Freight"]

    print(f"[*] Preprocessing complete. Final dataset shape: {X.shape}")

    return X, y


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DB_PATH = os.path.join(BASE_DIR, "data", "inventory.db")

    X_data, y_data = load_and_preprocess_data(DB_PATH)