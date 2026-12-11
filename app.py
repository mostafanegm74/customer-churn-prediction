"""Streamlit app: score one customer or a whole CSV.

    streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.predict import load_bundle, score

st.set_page_config(page_title="Customer churn predictor", page_icon="📉")
st.title("Customer churn predictor")
st.caption("Estimates how likely a telecom customer is to leave, and whether a retention offer pays off.")

try:
    bundle = load_bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

YN = ["No", "Yes"]
one, batch = st.tabs(["One customer", "Upload a CSV"])

with one:
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider("Tenure (months)", 0, 72, 5)
        monthly = st.number_input("Monthly charges ($)", 15.0, 120.0, 80.0, step=1.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless billing", YN, index=1)
    with c2:
        senior = st.selectbox("Senior citizen", YN)
        partner = st.selectbox("Partner", YN)
        dependents = st.selectbox("Dependents", YN)
        security = st.selectbox("Online security", YN)
        support = st.selectbox("Tech support", YN)
        streaming = st.selectbox("Streaming TV and movies", YN)

    no_net = internet == "No"
    net = lambda v: "No internet service" if no_net else v
    row = pd.DataFrame([{
        "gender": "Female", "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": internet, "OnlineSecurity": net(security), "OnlineBackup": net("No"),
        "DeviceProtection": net("No"), "TechSupport": net(support), "StreamingTV": net(streaming),
        "StreamingMovies": net(streaming), "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": monthly * tenure}])
    r = score(row, bundle).iloc[0]
    st.metric("Churn probability", f"{r['churn_probability']:.0%}", help=f"Model: {bundle['name']}")
    if r["contact"]:
        st.warning(f"High risk: send a retention offer (threshold {bundle['threshold']:.2f}).")
    else:
        st.success(f"Below the {bundle['threshold']:.2f} threshold: no offer needed.")

with batch:
    st.write("Upload a CSV with the same columns as the IBM Telco churn data.")
    f = st.file_uploader("CSV file", type="csv")
    if f is not None:
        try:
            out = score(pd.read_csv(f), bundle)
        except ValueError as e:
            st.error(str(e))
        else:
            st.write(f"{int(out['contact'].sum())} of {len(out)} customers flagged for a retention offer.")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
