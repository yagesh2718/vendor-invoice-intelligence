import sqlite3
import pandas as pd

def load_and_preprocess_classification_data(db_path: str):
    print("--- Loading and Preprocessing Invoice Risk Data ---")
    
    # Load invoice and purchase data using a SQL CTE
    with sqlite3.connect(db_path) as conn:
        query = """
        WITH purchase_agg AS (
            SELECT 
                p.PONumber,
                COUNT(DISTINCT p.Brand) AS total_brands,
                SUM(p.Quantity) AS total_item_quantity,
                SUM(p.Dollars) AS total_item_dollars,
                AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
            FROM purchases p
            GROUP BY p.PONumber
        )
        SELECT 
            vi.PONumber,
            vi.Quantity AS invoice_quantity,
            vi.Dollars AS invoice_dollars,
            vi.Freight,
            (julianday(vi.invoiceDate) - julianday(vi.PODate)) AS days_po_to_invoice,
            (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
            pa.total_brands,
            pa.total_item_quantity,
            pa.total_item_dollars,
            pa.avg_receiving_delay
        FROM vendor_invoice vi
        LEFT JOIN purchase_agg pa ON vi.PONumber = pa.PONumber
        """
        df = pd.read_sql_query(query, conn)
        
    # Generate the binary risk label
    def create_invoice_risk_label(row):
        if abs(row["invoice_dollars"] - row["total_item_dollars"]) > 5:
            return 1
        if row["avg_receiving_delay"] > 10:
            return 1
        return 0

    df["flag_invoice"] = df.apply(create_invoice_risk_label, axis=1)

    # Remove rows with incomplete aggregated purchase data
    df = df.dropna()
    
    # Use only model input features
    features = [
        'invoice_quantity', 'invoice_dollars', 'Freight', 
        'days_po_to_invoice', 'total_item_quantity'
    ]
    
    X = df[features]
    y = df['flag_invoice']
    
    print(f"[*] Preprocessing complete. Final dataset shape: {X.shape}")
    return X, y