
import os
import io
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MediPredict | Healthcare Analytics",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================================================
# 2. LOAD TRAINED MODEL AND FEATURES
# =========================================================

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "insurance_model.pkl")
    features_path = os.path.join(BASE_DIR, "insurance_features.pkl")

    model = joblib.load(model_path)
    feature_names = joblib.load(features_path)

    return model, feature_names


try:
    model, feature_names = load_model()
except Exception as error:
    st.error(f"Unable to load the prediction model: {error}")
    st.stop()


# =========================================================
# 3. SESSION STATE: PREDICTION HISTORY
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# =========================================================
# 4. CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
    .main {
        background-color: #f5f8fc;
    }

    h1, h2, h3 {
        color: #102a43;
    }

    .stButton > button {
        background-color: #087e8b;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
    }

    .stButton > button:hover {
        background-color: #05616b;
        color: white;
    }

    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e0e7ef;
        text-align: center;
    }

    .subtitle {
        color: #526777;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. FEATURE PREPARATION
# =========================================================

def prepare_features(age, sex, bmi, children, smoker, region):

    customer = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    customer_encoded = pd.get_dummies(
        customer,
        columns=["sex", "smoker", "region"],
        drop_first=True,
        dtype=int
    )

    customer_encoded = customer_encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    return customer_encoded


# =========================================================
# 6. PREDICTION FUNCTION
# =========================================================

def predict_cost(age, sex, bmi, children, smoker, region):

    features = prepare_features(
        age,
        sex,
        bmi,
        children,
        smoker,
        region
    )

    prediction = model.predict(features)[0]

    return float(prediction)


# =========================================================
# 7. PDF REPORT GENERATION
# =========================================================

def generate_pdf_report(
    age,
    sex,
    bmi,
    children,
    smoker,
    region,
    predicted_cost,
    report_date=None,
    report_reference=None
):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    story = []

    if report_date is None:
        report_date = datetime.now().strftime("%d %B %Y, %I:%M %p")

    if report_reference is None:
        report_reference = datetime.now().strftime(
            "MED-%Y%m%d-%H%M%S"
        )

    story.append(
        Paragraph(
            "<b>MediPredict</b>",
            styles["Title"]
        )
    )

    story.append(
        Paragraph(
            "Medical Insurance Cost Estimation Report",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"Report Reference: {report_reference}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"Date Generated: {report_date}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Customer Information",
            styles["Heading2"]
        )
    )

    customer_data = [
        ["Customer Detail", "Value"],
        ["Age", str(age)],
        ["Sex", sex.title()],
        ["BMI", str(bmi)],
        ["Number of Children", str(children)],
        ["Smoking Status", smoker.title()],
        ["Region", region.title()]
    ]

    customer_table = Table(
        customer_data,
        colWidths=[240, 220]
    )

    customer_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102a43")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ])
    )

    story.append(customer_table)

    story.append(Spacer(1, 30))

    story.append(
        Paragraph(
            "Estimated Insurance Charges",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"<b>${predicted_cost:,.2f}</b>",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 30))

    story.append(
        Paragraph(
            "Disclaimer: This report contains a machine-learning "
            "estimate based on historical data. It is not an actual "
            "insurance quote or medical advice.",
            styles["Normal"]
        )
    )

    document.build(story)

    pdf_data = buffer.getvalue()
    buffer.close()

    return pdf_data


# =========================================================
# 8. BULK CSV PROCESSING
# =========================================================

def process_bulk_csv(uploaded_file):

    required_columns = [
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region"
    ]

    df = pd.read_csv(uploaded_file)

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    predictions = []
    skipped_rows = []

    for index, row in df.iterrows():

        try:
            age = int(row["age"])
            sex = str(row["sex"]).strip().lower()
            bmi = float(row["bmi"])
            children = int(row["children"])
            smoker = str(row["smoker"]).strip().lower()
            region = str(row["region"]).strip().lower()

            if not 18 <= age <= 100:
                raise ValueError("Age must be between 18 and 100.")

            if sex not in ["male", "female"]:
                raise ValueError("Invalid sex value.")

            if bmi <= 0:
                raise ValueError("BMI must be greater than zero.")

            if children < 0:
                raise ValueError("Children cannot be negative.")

            if smoker not in ["yes", "no"]:
                raise ValueError("Smoker must be yes or no.")

            if region not in [
                "southwest",
                "southeast",
                "northwest",
                "northeast"
            ]:
                raise ValueError("Invalid region.")

            predicted_cost = predict_cost(
                age,
                sex,
                bmi,
                children,
                smoker,
                region
            )

            result = row.to_dict()
            result["predicted_charges"] = round(
                predicted_cost, 2
            )

            predictions.append(result)

        except Exception as error:

            skipped_rows.append({
                "row_number": index + 2,
                "reason": str(error)
            })

    return (
        pd.DataFrame(predictions),
        pd.DataFrame(skipped_rows)
    )


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🏥 MediPredict")

st.sidebar.caption(
    "Healthcare Cost Estimation Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Single Prediction",
        "Bulk CSV Prediction",
        "Analytics",
        "Prediction Insights",
        "Prediction History",
        "About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "MediPredict uses machine learning to estimate "
    "medical insurance costs."
)


# =========================================================
# 10. HOME DASHBOARD
# =========================================================

if page == "Home Dashboard":

    st.title("🏥 Welcome to MediPredict")

    st.markdown(
        '<p class="subtitle">Your Healthcare Cost Estimation and '
        'Analytics Platform</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Records",
        "1,069"
    )

    col2.metric(
        "Model R² Score",
        "90.09%"
    )

    col3.metric(
        "Prediction Model",
        "Gradient Boosting"
    )

    st.markdown("---")

    st.subheader("About the Platform")

    st.write(
        """
        MediPredict is a machine-learning application designed
        to estimate individual medical insurance costs using
        customer information.

        The platform uses a trained Gradient Boosting model
        to generate estimated insurance charges.
        """
    )

    st.subheader("Platform Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **1. Single Customer Prediction**

        Estimate insurance costs for an individual customer.

        **2. Bulk CSV Prediction**

        Upload customer records and generate predictions
        for multiple customers.
        """)

    with col2:
        st.markdown("""
        **3. Analytics**

        Explore insurance data through interactive charts.

        **4. Prediction Insights**

        Understand the factors that influence model predictions.

        **5. Prediction History**

        Review predictions made during your current session.

        **6. PDF Reports**

        Download individual prediction reports.
        """)


# =========================================================
# 11. SINGLE CUSTOMER PREDICTION
# =========================================================

elif page == "Single Prediction":

    st.title("🔍 Single Customer Prediction")

    st.write(
        "Enter customer information to estimate insurance costs."
    )

    with st.form("customer_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            sex = st.selectbox(
                "Sex",
                ["Male", "Female"]
            )

            bmi = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=70.0,
                value=25.0,
                step=0.1
            )

        with col2:

            children = st.number_input(
                "Number of Children",
                min_value=0,
                max_value=10,
                value=1
            )

            smoker = st.selectbox(
                "Smoking Status",
                ["No", "Yes"]
            )

            region = st.selectbox(
                "Region",
                [
                    "Southwest",
                    "Southeast",
                    "Northwest",
                    "Northeast"
                ]
            )

        submitted = st.form_submit_button(
            "Estimate Insurance Cost",
            width="stretch"
        )

    if submitted:

        predicted_cost = predict_cost(
            age,
            sex.lower(),
            bmi,
            children,
            smoker.lower(),
            region.lower()
        )

        prediction_time = datetime.now().strftime(
            "%d %B %Y, %I:%M %p"
        )

        report_reference = datetime.now().strftime(
            "MED-%Y%m%d-%H%M%S-%f"
        )

        customer_record = {
            "Date": prediction_time,
            "Reference": report_reference,
            "Age": age,
            "Sex": sex,
            "BMI": bmi,
            "Children": children,
            "Smoker": smoker,
            "Region": region,
            "Predicted Charges": round(predicted_cost, 2)
        }

        st.session_state.prediction_history.append(
            customer_record
        )

        st.success("Prediction generated successfully!")

        st.subheader("Estimated Insurance Cost")

        st.metric(
            "Predicted Insurance Charges",
            f"${predicted_cost:,.2f}"
        )

        st.caption(
            "This is a machine-learning estimate, not an actual quote."
        )

        pdf_report = generate_pdf_report(
            age,
            sex,
            bmi,
            children,
            smoker,
            region,
            predicted_cost,
            prediction_time,
            report_reference
        )

        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_report,
            file_name=f"MediPredict_{report_reference}.pdf",
            mime="application/pdf"
        )


# =========================================================
# 12. BULK CSV PREDICTION
# =========================================================

elif page == "Bulk CSV Prediction":

    st.title("📂 Bulk CSV Prediction")

    st.write(
        "Upload a CSV file containing multiple customer records."
    )

    st.subheader("Required CSV Columns")

    st.code(
        "age, sex, bmi, children, smoker, region"
    )

    sample_data = pd.DataFrame({
        "age": [30, 45],
        "sex": ["male", "female"],
        "bmi": [25.0, 30.5],
        "children": [1, 2],
        "smoker": ["no", "yes"],
        "region": ["southwest", "northeast"]
    })

    st.download_button(
        "Download Sample CSV Template",
        sample_data.to_csv(index=False),
        file_name="medipredict_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            if st.button("Generate Bulk Predictions"):

                results, skipped = process_bulk_csv(
                    uploaded_file
                )

                if not results.empty:

                    st.success(
                        f"{len(results)} customer predictions generated."
                    )

                    st.dataframe(
                        results,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Prediction Results",
                        results.to_csv(index=False),
                        file_name="medipredict_results.csv",
                        mime="text/csv"
                    )

                else:

                    st.warning(
                        "No valid customer records were found."
                    )

                if not skipped.empty:

                    st.warning(
                        f"{len(skipped)} records were skipped."
                    )

                    st.dataframe(
                        skipped,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Skipped Records",
                        skipped.to_csv(index=False),
                        file_name="medipredict_skipped_rows.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(f"Error processing CSV: {error}")


# =========================================================
# 13. ANALYTICS
# =========================================================

elif page == "Analytics":

    st.title("📊 Insurance Analytics")

    dataset_path = os.path.join(
        BASE_DIR,
        "insurance.csv"
    )

    try:

        df = pd.read_csv(dataset_path)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Dataset Records",
            f"{len(df):,}"
        )

        col2.metric(
            "Average Charges",
            f"${df['charges'].mean():,.2f}"
        )

        col3.metric(
            "Average Age",
            f"{df['age'].mean():.1f} years"
        )

        st.markdown("---")

        st.subheader("Insurance Charges Distribution")

        fig1 = px.histogram(
            df,
            x="charges",
            nbins=30,
            title="Distribution of Insurance Charges"
        )

        st.plotly_chart(
            fig1,
            width="stretch"
        )

        st.subheader("Smoking Status vs Insurance Charges")

        fig2 = px.box(
            df,
            x="smoker",
            y="charges",
            color="smoker",
            title="Insurance Charges by Smoking Status"
        )

        st.plotly_chart(
            fig2,
            width="stretch"
        )

        st.subheader("Age vs Insurance Charges")

        fig3 = px.scatter(
            df,
            x="age",
            y="charges",
            color="smoker",
            title="Age and Insurance Charges"
        )

        st.plotly_chart(
            fig3,
            width="stretch"
        )

        st.subheader("BMI vs Insurance Charges")

        fig4 = px.scatter(
            df,
            x="bmi",
            y="charges",
            color="smoker",
            title="BMI and Insurance Charges"
        )

        st.plotly_chart(
            fig4,
            width="stretch"
        )

    except Exception as error:

        st.error(
            f"Unable to load the insurance dataset: {error}"
        )


# =========================================================
# 14. PREDICTION INSIGHTS
# =========================================================

elif page == "Prediction Insights":

    st.title("💡 Prediction Insights")

    st.write(
        "Explore the relative importance of features "
        "used by the trained model."
    )

    importance_data = pd.DataFrame({
        "Feature": [
            "Smoking Status",
            "BMI",
            "Age",
            "Children",
            "Southwest Region",
            "Sex",
            "Northwest Region",
            "Southeast Region"
        ],

        "Importance": [
            0.672198,
            0.187525,
            0.123421,
            0.014558,
            0.000877,
            0.000718,
            0.000389,
            0.000313
        ]
    })

    importance_data["Importance (%)"] = (
        importance_data["Importance"] * 100
    )

    fig = px.bar(
        importance_data.sort_values(
            "Importance (%)",
            ascending=True
        ),
        x="Importance (%)",
        y="Feature",
        orientation="h",
        title="Model Feature Importance",
        text="Importance (%)"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Key Findings")

    st.write("""
    - Smoking status is the most influential feature in this model.
    - BMI is another important predictor.
    - Age also contributes to estimated insurance charges.
    - The number of children has a smaller relative importance.
    - Sex and geographical region have relatively low importance.

    **Important:** Feature importance describes how the trained
    model uses information. It does not prove that a feature
    directly causes higher insurance charges.
    """)


# =========================================================
# 15. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.title("📜 Prediction History")

    st.write(
        "Review the individual predictions made during your "
        "current MediPredict session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            history_df.to_csv(index=False),
            file_name="medipredict_prediction_history.csv",
            mime="text/csv"
        )

        st.markdown("---")

        st.subheader("Prediction History Summary")

        st.metric(
            "Average Estimated Charges",
            f"${history_df['Predicted Charges'].mean():,.2f}"
        )

        st.metric(
            "Highest Estimated Charges",
            f"${history_df['Predicted Charges'].max():,.2f}"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.success(
                "Prediction history cleared."
            )

            st.rerun()

    else:

        st.info(
            "No prediction history is available yet. "
            "Make a prediction under Single Prediction "
            "to see it here."
        )


# =========================================================
# 16. ABOUT
# =========================================================

elif page == "About":

    st.title("ℹ️ About MediPredict")

    st.write("""
    MediPredict is a healthcare cost estimation platform
    developed using machine learning.

    It uses customer demographic and lifestyle information
    to estimate medical insurance charges.
    """)

    st.subheader("Project Information")

    st.write("""
    **Machine Learning Model:** Gradient Boosting Regressor

    **Dataset:** Medical Insurance Dataset

    **Training Records:** 1,069

    **R² Score:** 90.09%

    **Mean Absolute Error:** $2,517.47

    **Root Mean Squared Error:** $4,268.28
    """)

    st.subheader("Disclaimer")

    st.warning("""
    MediPredict provides estimates based on historical data.
    Its predictions are not actual insurance quotes,
    professional financial advice, or medical advice.
    """)

    st.markdown("---")

    st.caption(
        "MediPredict | Healthcare Analytics and Machine Learning"
    )
