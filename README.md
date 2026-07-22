# 🧾 Vendor Invoice Intelligence System

An AI-powered application designed to automate freight cost estimation and flag anomalous vendor invoices for manual review. This project helps finance and procurement teams reduce manual workload, catch billing discrepancies, and prevent fraudulent or erroneous payments.

---

## 🚀 Features

This system is divided into two core machine learning modules:

### 1. Freight Cost Predictor
* **Goal:** Estimate the true freight cost for an invoice based on purchase volume and shipping timelines.
* **Algorithm:** Linear Regression. (Selected over complex ensembles due to perfect linear extrapolation and high business explainability).
* **Input Features:** Invoice Dollars, Total Quantity, Lead Time (Days), and Invoice Month.

### 2. Invoice Risk Flagging (Anomaly Detection)
* **Goal:** Automatically flag suspicious invoices (e.g., quantity mismatches, extreme delays, overbilling) for human review.
* **Algorithm:** Random Forest Classifier.
* **Business Logic:** Utilizes an industry-standard **0.30 decision threshold** directly in the backend to prioritize *Recall*. This ensures the system catches maximum potential risks while keeping false alarms at a manageable level for Accounts Payable (AP) teams without requiring manual hyperparameter tuning on the frontend.

---

## 📈 Model Performance Metrics

### Invoice Risk Flagging (Random Forest at 0.30 Threshold)
* **Recall (Risk Catch Rate):** 79.0% (Successfully catches the vast majority of anomalous invoices)
* **Precision:** 76.0% (When an invoice is flagged, it is a genuine anomaly 76% of the time)
* **Overall Accuracy:** 84.0%
* **F1-Score:** 0.78
* **Business Impact:** Out of 1,109 test invoices, the model successfully auto-approved 631 safe invoices and caught 304 risky ones, leaving only 94 false alarms for manual review.

### Freight Cost Predictor (Linear Regression)
* **Test R² Score:** 0.9952
* **Time-Series CV Average R²:** 0.9859 (Std Dev: 0.0138)
* **Key Driver:** Invoice Dollars (Correlation: 0.985, Permutation Importance: 2.17)

---

## 📂 Project Structure

```text
Vendor-Invoice-Intelligence-System/
│
├── data/                       # Contains the SQLite database (inventory.db)
├── freight_cost_prediction/    # Training and evaluation scripts for the freight model
├── invoice_flagging/           # Training and evaluation scripts for the risk classification model
├── inference/                  # Backend inference scripts connecting the UI to the models
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
├── models/                     # Saved ML artifacts (.pkl files and scalers)
├── notebooks/                  # Jupyter notebooks for EDA and initial model prototyping
├── app.py                      # Streamlit frontend web application
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
