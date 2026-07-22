import streamlit as st
import pandas as pd
import sys
import os

# Make inference modules available for import
sys.path.append(os.path.join(os.path.dirname(__file__), 'inference'))

try:
    from inference.predict_freight import predict_freight_cost
    from inference.predict_invoice_flag import predict_invoice_flag
except ModuleNotFoundError:
    st.error("Could not find the inference modules. Ensure 'app.py' is in the root directory and your 'inference' folder has '__init__.py'.")

# Configure the Streamlit application
st.set_page_config(
    page_title="Vendor Invoice Intelligence",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar navigation
st.sidebar.title("Navigation")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("Select Module:", ["Freight Cost Predictor", "Invoice Risk Flagging"])

st.sidebar.markdown("---")
st.sidebar.info(
    "**Vendor Invoice Intelligence System**\n\n"
    "An AI-powered system designed to automate freight estimation and flag anomalous invoices for manual review."
)

# Freight Cost Predictor
if app_mode == "Freight Cost Predictor":
    st.title("🚛 Freight Cost Predictor")
    st.markdown("Estimate the true freight cost for an invoice based on purchase volume and lead times.")
    
    with st.form("freight_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            dollars = st.number_input("Invoice Total (Dollars)", min_value=0.0, value=15000.0, step=100.0)
            quantity = st.number_input("Total Quantity (Units)", min_value=1, value=200, step=10)
            
        with col2:
            lead_time = st.number_input("Lead Time (Days from PO to Invoice)", min_value=0, value=14, step=1)
            invoice_month = st.selectbox("Invoice Month", options=list(range(1, 13)), index=0, format_func=lambda x: [
                "January", "February", "March", "April", "May", "June", 
                "July", "August", "September", "October", "November", "December"][x-1])
            
        submit_freight = st.form_submit_button("Predict Freight Cost")
        
    if submit_freight:
        input_data = {
            "Dollars": [dollars],
            "Quantity": [quantity],
            "LeadTime_Days": [lead_time],
            "InvoiceMonth": [invoice_month]
        }
        
        try:
            with st.spinner("Calculating freight estimate..."):
                result_df = predict_freight_cost(input_data)
                predicted_freight = result_df['Predicted_Freight_Amt'].iloc[0]
                
            st.success("Prediction Complete!")
            st.metric(label="Estimated Freight Cost", value=f"${predicted_freight:,.2f}")
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
# Invoice Risk Flagging
elif app_mode == "Invoice Risk Flagging":
    st.title("🚨 Invoice Risk Flagging")
    st.markdown("Analyze incoming invoices for abnormal pricing, delays, or quantity mismatches to determine if manual review is required.")
    
    with st.form("risk_form"):
        st.subheader("Invoice Details")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            inv_dollars = st.number_input("Invoice Dollars", min_value=0.0, value=1500.0)
            inv_quantity = st.number_input("Invoice Quantity", min_value=1, value=150)
            
        with col2:
            freight = st.number_input("Freight Charged", min_value=0.0, value=25.0)
            days_po_to_inv = st.number_input("Days (PO to Invoice)", min_value=0, value=14)
            
        with col3:
            item_quantity = st.number_input("Total Item Quantity (from PO)", min_value=1, value=150)
            st.caption("Mismatch between Invoice Quantity and PO Quantity increases risk.")
        
        submit_risk = st.form_submit_button("Analyze Invoice Risk")
        
    if submit_risk:
        input_data = {
            "invoice_quantity": [inv_quantity],
            "invoice_dollars": [inv_dollars],
            "Freight": [freight],
            "days_po_to_invoice": [days_po_to_inv],
            "total_item_quantity": [item_quantity]
        }
        
        try:
            with st.spinner("Analyzing risk factors..."):
                result_df = predict_invoice_flag(input_data)
                
                action = result_df['Action'].iloc[0]
                risk_prob = result_df['Risk_Probability'].iloc[0]
                
            if action == "MANUAL REVIEW":
                st.error(f"⚠️ **{action} REQUIRED**")
                st.write(f"The model has flagged this invoice with a **{risk_prob}** probability of being anomalous/risky.")
            else:
                st.success(f"✅ **{action}**")
                st.write(f"This invoice looks safe. Risk probability is only **{risk_prob}**.")
                
        except Exception as e:
            st.error(f"An error occurred during risk analysis: {e}")