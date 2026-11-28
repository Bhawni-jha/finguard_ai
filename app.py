
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# PAGE CONFIGURATION
st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
h1 {
    color: #14213d;
}

div[data-testid="stMetric"] {
    background-color: #202938;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetric"] label {
    color: #cbd5e1 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}

div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #34d399 !important;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL AND FILES
@st.cache_resource
def load_resources():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    numerical_columns = joblib.load("models/numerical_columns.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    reference_data = pd.read_csv(
        "data/processed/cleaned_churn.csv"
    )
    return model, scaler, numerical_columns, feature_columns, reference_data


try:
    model, scaler, numerical_columns, feature_columns, reference_data = load_resources()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# SESSION HISTORY
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# PREPROCESS CUSTOMER INPUT
def prepare_features(input_df):

    df = input_df.copy()

    df = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    required_columns = [
        column for column in reference_data.columns
        if column not in ["Churn", "customerID"]
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[required_columns]

    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].astype("string").str.strip()
        mode_values = reference_data[column].mode()

        fill_value = mode_values.iloc[0]
        df[column] = df[column].fillna(fill_value)

    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        median_value = reference_data[column].median()
        df[column] = df[column].fillna(median_value)

    # ENCODING
    encoded_df = pd.get_dummies(
        df,
        drop_first=True,
        dtype=int
    )

    # MATCH TRAINING FEATURES
    encoded_df = encoded_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # SCALE NUMERICAL FEATURES
    encoded_df[numerical_columns] = scaler.transform(
        encoded_df[numerical_columns]
    )

    return encoded_df


# PREDICTION FUNCTION
def predict_customer(input_df):

    processed_data = prepare_features(input_df)

    predictions = model.predict(processed_data)
    probabilities = model.predict_proba(processed_data)[:, 1]

    return predictions, probabilities


# RISK LEVEL
def get_risk_level(probability):

    if probability < 0.30:
        return "Low"

    elif probability < 0.60:
        return "Medium"

    return "High"


# SIDEBAR
st.sidebar.title("🛡️ FinGuard AI")
st.sidebar.caption("Customer Churn Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Single Prediction",
        "Bulk Prediction",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("ML Model: Logistic Regression")


# DASHBOARD
if page == "Dashboard":

    st.title("FinGuard AI Dashboard")
    st.write("Customer Churn Analysis and Prediction")

    total_customers = len(reference_data)

    churned = (
        reference_data["Churn"] == "Yes"
    ).sum()

    retained = (
        reference_data["Churn"] == "No"
    ).sum()

    churn_rate = (
        churned / total_customers * 100
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", int(churned))
    col3.metric("Retained Customers", int(retained))
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        chart_data = pd.DataFrame({
            "Status": ["Churned", "Retained"],
            "Customers": [churned, retained]
        })

        st.bar_chart(
            chart_data.set_index("Status")
        )

    with right:
        st.subheader("Customer Contract Distribution")

        contract_data = (
            reference_data["Contract"]
            .value_counts()
        )

        st.bar_chart(contract_data)

    st.info(
        "Use Single Prediction to analyze one customer "
        "or Bulk Prediction to analyze a CSV file."
    )


# SINGLE CUSTOMER PREDICTION
elif page == "Single Prediction":

    st.title("Customer Churn Prediction")
    st.write("Enter customer information to predict churn risk.")

    with st.form("customer_form"):

        st.subheader("Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

        with col2:
            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

        with col3:
            partner = st.selectbox(
                "Has Partner?", ["Yes", "No"]
            )

        dependents = st.selectbox(
            "Has Dependents?", ["Yes", "No"]
        )

        st.divider()
        st.subheader("Service Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

        with col2:
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with col3:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        col1, col2 = st.columns(2)

        with col1:
            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"]
            )

        with col2:
            tech_support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes", "No internet service"]
            )

        st.divider()
        st.subheader("Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col2:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        st.divider()
        st.subheader("Financial Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with col2:
            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

        with col3:
            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        try:
            predictions, probabilities = predict_customer(customer)

            prediction = int(predictions[0])
            probability = float(probabilities[0])

            risk = get_risk_level(probability)

            st.divider()
            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Prediction",
                "Churn" if prediction == 1 else "Stay"
            )

            col3.metric("Risk Level", risk)

            st.progress(probability)

            if prediction == 1:
                st.error(
                    "This customer is predicted to churn."
                )
            else:
                st.success(
                    "This customer is predicted to stay."
                )

            st.session_state.prediction_history.append({
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Tenure": tenure,
                "Contract": contract,
                "Monthly Charges": monthly,
                "Churn Probability": round(probability * 100, 2),
                "Prediction": "Churn" if prediction == 1 else "Stay",
                "Risk Level": risk
            })

        except Exception as error:
            st.error(f"Prediction error: {error}")


# BULK CUSTOMER PREDICTION
elif page == "Bulk Prediction":

    st.title("Bulk Customer Prediction")

    st.write(
        "Upload a CSV containing customer details "
        "to predict churn for multiple customers."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            bulk_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(bulk_data.head())

            if st.button(
                "Predict All Customers",
                use_container_width=True
            ):

                predictions, probabilities = predict_customer(
                    bulk_data
                )

                result = bulk_data.copy()

                result["Churn_Prediction"] = [
                    "Churn" if value == 1 else "Stay"
                    for value in predictions
                ]

                result["Churn_Probability"] = (
                    probabilities * 100
                ).round(2)

                result["Risk_Level"] = [
                    get_risk_level(value)
                    for value in probabilities
                ]

                st.success("Bulk predictions completed!")

                st.dataframe(
                    result,
                    use_container_width=True
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Customers",
                    len(result)
                )

                col2.metric(
                    "Predicted Churn",
                    int((predictions == 1).sum())
                )

                col3.metric(
                    "Predicted Stay",
                    int((predictions == 0).sum())
                )

                csv_data = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="finguard_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:
            st.error(f"Error processing CSV: {error}")


# PREDICTION HISTORY
elif page == "Prediction History":

    st.title("Prediction History")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History",
            csv_data,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info("No predictions have been made in this session yet.")


# ABOUT PROJECT
elif page == "About Project":

    st.title("About FinGuard AI")

    st.write("""
    FinGuard AI is a machine-learning-based customer churn
    prediction application.

    The project analyzes customer information and predicts
    the probability of a customer leaving a company.

    **Machine Learning Algorithms**

    - Logistic Regression
    - Decision Tree
    - Gradient Boosting

    **Selected Model:** Logistic Regression

    **Best Model Accuracy:** 80.62%

    **ROC-AUC:** 0.8422

    **Technology Stack**

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    """)

    st.warning(
        "Predictions are estimates, not guarantees of customer behavior. "
        "Risk levels are illustrative probability bands."
    )

st.sidebar.divider()
st.sidebar.caption("FinGuard AI | Customer Intelligence")
