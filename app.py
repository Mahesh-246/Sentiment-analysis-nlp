
import re
import sys
import types
import string
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import joblib


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sentiment Analysis",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. PREPROCESSING FUNCTION
# ===========================================================

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Preserve negation words
    negation_words = {
        "no", "not", "nor", "never", "neither",
        "nobody", "nothing", "nowhere", "n't"
    }

    stop_words = ENGLISH_STOP_WORDS - negation_words

    words = [
        word for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)


# ============================================================
# 3. PREPROCESSING MODULE COMPATIBILITY
# ============================================================

# Supports saved models that reference preprocessing.clean_text

preprocessing_module = types.ModuleType("preprocessing")
preprocessing_module.clean_text = clean_text

sys.modules["preprocessing"] = preprocessing_module


# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f4f7fc;
}

/* Compact page layout */
.block-container {
    max-width: 1200px;
    padding-top: 1rem;
    padding-bottom: 1rem;
}

/* Header */
.header {
    background: linear-gradient(100deg, #142b59, #2563eb);
    padding: 20px 25px;
    border-radius: 14px;
    color: white;
    margin-bottom: 15px;
}

.header h1 {
    font-size: 27px;
    margin: 0;
    font-weight: 750;
    color: white;
}

.header p {
    font-size: 13px;
    margin-top: 5px;
    margin-bottom: 0;
    color: #dbeafe;
}

/* Section headings */
.section-heading {
    color: #172554;
    font-size: 21px;
    font-weight: 750;
    margin: 12px 0;
}

/* Metric cards */
.metric-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 15px 10px;
    text-align: center;
    min-height: 95px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.04);
}

.metric-title {
    font-size: 12px;
    color: #64748b;
    font-weight: 600;
}

.metric-value {
    font-size: 25px;
    font-weight: 800;
    color: #172554;
    margin-top: 5px;
}

/* Sentiment result cards */
.result-card {
    padding: 20px;
    border-radius: 13px;
    text-align: center;
    margin: 12px 0;
}

.positive {
    background: #dcfce7;
    border: 1px solid #86efac;
    color: #166534;
}

.negative {
    background: #fee2e2;
    border: 1px solid #fca5a5;
    color: #991b1b;
}

.neutral {
    background: #fef3c7;
    border: 1px solid #fcd34d;
    color: #92400e;
}

.result-label {
    font-size: 27px;
    font-weight: 800;
}

.result-subtitle {
    font-size: 13px;
}

/* Information cards */
.info-card {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    min-height: 100px;
}

.info-card h4 {
    color: #1e3a8a;
    margin-bottom: 7px;
    font-size: 16px;
}

.info-card p {
    color: #64748b;
    font-size: 13px;
}

/* Buttons */
.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 650;
    min-height: 40px;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}

/* Navigation tabs */
.stTabs [data-baseweb="tab"] {
    font-size: 14px;
    font-weight: 700;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 11px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).parent /
        "final_sentiment_pipeline.pkl"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "final_sentiment_pipeline.pkl was not found."
        )

    with open(model_path, "rb") as file:
        model = joblib.load(file)

    return model


try:
    model = load_model()

except Exception as error:

    st.error("Unable to load the trained model.")

    st.exception(error)

    st.stop()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def predict_reviews(texts):

    predictions = model.predict(texts)

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(texts)

    results = pd.DataFrame({
        "Predicted Sentiment": predictions
    })

    if probabilities is not None:

        results["Confidence (%)"] = (
            probabilities.max(axis=1) * 100
        ).round(2)

    return results, probabilities


def get_sentiment_style(sentiment):

    sentiment = str(sentiment).lower()

    if sentiment == "positive":
        return "😊", "positive", "Positive Sentiment"

    elif sentiment == "negative":
        return "😞", "negative", "Negative Sentiment"

    return "😐", "neutral", "Neutral Sentiment"


def create_excel(results):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        results.to_excel(
            writer,
            index=False,
            sheet_name="Predictions"
        )

    output.seek(0)

    return output


def metric_card(title, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def sentiment_chart(results):

    counts = (
        results["Predicted Sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        )
    )

    chart_data = pd.DataFrame({
        "Sentiment": counts.index,
        "Count": counts.values
    })

    return chart_data


# ============================================================
# 7. APPLICATION HEADER
# ============================================================

st.markdown("""
<div class="header">
    <h1>Sentiment Analysis</h1>
    <p>Customer Review Classification using NLP and Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. MODEL INFORMATION STRIP
# ============================================================

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.caption("🤖 MODEL")
    st.markdown("**Logistic Regression**")

with info2:
    st.caption("📝 FEATURE EXTRACTION")
    st.markdown("**TF-IDF**")

with info3:
    st.caption("🎯 CLASSES")
    st.markdown("**3 Sentiments**")

with info4:
    st.caption("⚙️ FRAMEWORK")
    st.markdown("**Streamlit**")


st.markdown("---")


# ============================================================
# 9. MAIN NAVIGATION
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "🏠 Dashboard",
    "🔍 Single Review",
    "📂 Bulk Analysis"
])


# ============================================================
# 10. DASHBOARD
# ============================================================

with tab1:

    st.markdown(
        '<div class="section-heading">Project Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze customer reviews and identify "
        "their opinions automatically."
    )

    # Main metric cards

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card("Sentiment Categories", "03")

    with col2:
        metric_card("Classification Model", "LR")

    with col3:
        metric_card("Text Representation", "TF-IDF")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Application Features</div>',
        unsafe_allow_html=True
    )

    feature1, feature2, feature3 = st.columns(3)

    with feature1:

        st.markdown("""
        <div class="info-card">
            <h4>🔍 Single Review</h4>
            <p>Analyze an individual customer review
            and predict its sentiment.</p>
        </div>
        """, unsafe_allow_html=True)

    with feature2:

        st.markdown("""
        <div class="info-card">
            <h4>📂 Bulk Analysis</h4>
            <p>Upload CSV or Excel files and
            classify multiple reviews.</p>
        </div>
        """, unsafe_allow_html=True)

    with feature3:

        st.markdown("""
        <div class="info-card">
            <h4>📊 Visualization</h4>
            <p>View sentiment distribution through
            interactive charts.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">How the System Works</div>',
        unsafe_allow_html=True
    )

    step1, step2, step3, step4 = st.columns(4)

    with step1:
        st.info("**01. Input**\n\nCustomer Review")

    with step2:
        st.info("**02. Processing**\n\nText Preprocessing")

    with step3:
        st.info("**03. Prediction**\n\nTF-IDF + Logistic Regression")

    with step4:
        st.success("**04. Output**\n\nSentiment Result")


# ============================================================
# 11. SINGLE REVIEW ANALYSIS
# ============================================================

with tab2:

    st.markdown(
        '<div class="section-heading">Single Review Sentiment Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter review below."
    )

    review = st.text_area(
        "Customer Review",
        placeholder=(
            "Example: The camera quality is excellent "
            "and battery backup is very good..."
        ),
        height=110
    )

    if st.button(
        "🚀 Analyze Review",
        key="single_analyze",
        use_container_width=True
    ):

        if not review.strip():

            st.warning("Please enter a review.")

        else:

            try:

                prediction_df, probabilities = predict_reviews(
                    [review]
                )

                sentiment = prediction_df.iloc[0][
                    "Predicted Sentiment"
                ]

                emoji, css_class, description = (
                    get_sentiment_style(sentiment)
                )

                st.markdown("---")

                st.markdown(
                    f"""
                    <div class="result-card {css_class}">
                        <div style="font-size:38px;">{emoji}</div>
                        <div class="result-label">{sentiment}</div>
                        <div class="result-subtitle">{description}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                with st.expander("View Cleaned Text"):
                    st.write(clean_text(review))

                if probabilities is not None:

                    confidence = float(
                        prediction_df.iloc[0]["Confidence (%)"]
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                    with col2:
                        st.metric(
                            "Predicted Sentiment",
                            sentiment
                        )

                    probability_df = pd.DataFrame({
                        "Sentiment": model.classes_,
                        "Probability": (
                            probabilities[0] * 100
                        )
                    })

                    fig = px.bar(
                        probability_df,
                        x="Sentiment",
                        y="Probability",
                        color="Sentiment",
                        text="Probability",
                        color_discrete_map={
                            "Positive": "#16a34a",
                            "Negative": "#dc2626",
                            "Neutral": "#f59e0b"
                        },
                        title="Sentiment Probability Distribution"
                    )

                    fig.update_traces(
                        texttemplate="%{text:.1f}%",
                        textposition="outside"
                    )

                    fig.update_layout(
                        height=280,
                        margin=dict(l=15, r=15, t=45, b=15),
                        showlegend=False,
                        yaxis_title="Probability (%)",
                        xaxis_title="",
                        plot_bgcolor="white",
                        paper_bgcolor="white"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.caption(
                    "Confidence is the model's predicted probability, "
                    "not a guarantee of prediction accuracy."
                )

            except Exception as error:

                st.error("Prediction failed.")

                st.exception(error)


# ============================================================
# 12. BULK REVIEW ANALYSIS
# ============================================================

with tab3:

    st.markdown(
        '<div class="section-heading">Bulk Review Sentiment Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a CSV or Excel dataset containing customer reviews."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV or Excel file",
        type=["csv", "xlsx"],
        key="bulk_upload"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                try:
                    df = pd.read_csv(
                        uploaded_file,
                        encoding="utf-8"
                    )

                except UnicodeDecodeError:

                    uploaded_file.seek(0)

                    df = pd.read_csv(
                        uploaded_file,
                        encoding="latin-1"
                    )

            else:

                df = pd.read_excel(uploaded_file)

            st.success(
                f"Uploaded successfully: {len(df)} records"
            )

            with st.expander("Preview Uploaded Dataset"):

                st.dataframe(
                    df.head(8),
                    use_container_width=True
                )

            # Select input format

            input_type = st.radio(
                "Review text format",
                [
                    "Single text column",
                    "Combine Title and Body"
                ],
                horizontal=True
            )

            review_series = None

            if input_type == "Single text column":

                selected_column = st.selectbox(
                    "Select review column",
                    df.columns.tolist()
                )

                review_series = df[selected_column]

            else:

                title_columns = [
                    col for col in df.columns
                    if str(col).strip().lower() == "title"
                ]

                body_columns = [
                    col for col in df.columns
                    if str(col).strip().lower() == "body"
                ]

                if title_columns and body_columns:

                    review_series = (
                        df[title_columns[0]].fillna("").astype(str)
                        + " "
                        + df[body_columns[0]].fillna("").astype(str)
                    )

                else:

                    st.error(
                        "Title and Body columns were not found. "
                        "Choose Single text column instead."
                    )

            if review_series is not None:

                review_series = (
                    review_series.fillna("")
                    .astype(str)
                    .str.strip()
                )

                valid_mask = review_series.ne("")

                valid_reviews = review_series.loc[
                    valid_mask
                ].tolist()

                col1, col2, col3 = st.columns(3)

                with col1:
                    metric_card("Total Records", len(df))

                with col2:
                    metric_card(
                        "Valid Reviews",
                        len(valid_reviews)
                    )

                with col3:
                    metric_card(
                        "Empty Reviews",
                        int((~valid_mask).sum())
                    )

                if st.button(
                    "🚀 Analyze All Reviews",
                    key="bulk_analyze",
                    use_container_width=True
                ):

                    if not valid_reviews:

                        st.warning("No valid reviews found.")

                    else:

                        with st.spinner(
                            "Analyzing customer reviews..."
                        ):

                            prediction_df, probabilities = (
                                predict_reviews(valid_reviews)
                            )

                        results = df.copy()

                        results["Cleaned Text"] = pd.NA
                        results["Predicted Sentiment"] = pd.NA
                        results["Confidence (%)"] = pd.NA

                        results.loc[
                            valid_mask,
                            "Cleaned Text"
                        ] = [clean_text(text) for text in valid_reviews]

                        results.loc[
                            valid_mask,
                            "Predicted Sentiment"
                        ] = prediction_df[
                            "Predicted Sentiment"
                        ].to_numpy()

                        if "Confidence (%)" in prediction_df.columns:

                            results.loc[
                                valid_mask,
                                "Confidence (%)"
                            ] = prediction_df[
                                "Confidence (%)"
                            ].to_numpy()

                        st.session_state["bulk_results"] = results

                        st.session_state["bulk_source"] = (
                            uploaded_file.name
                        )

                if "bulk_results" in st.session_state:

                    results = st.session_state["bulk_results"]

                    st.markdown("---")

                    st.markdown(
                        '<div class="section-heading">'
                        'Sentiment Analysis Results'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    analyzed = results[
                        results["Predicted Sentiment"].notna()
                    ]

                    counts = analyzed[
                        "Predicted Sentiment"
                    ].value_counts()

                    positive = int(counts.get("Positive", 0))
                    negative = int(counts.get("Negative", 0))
                    neutral = int(counts.get("Neutral", 0))

                    # Summary cards

                    c1, c2, c3, c4 = st.columns(4)

                    with c1:
                        metric_card("Analyzed", len(analyzed))

                    with c2:
                        metric_card("😊 Positive", positive)

                    with c3:
                        metric_card("😞 Negative", negative)

                    with c4:
                        metric_card("😐 Neutral", neutral)

                    # Compact charts

                    chart_data = sentiment_chart(analyzed)

                    chart1, chart2 = st.columns(2)

                    with chart1:

                        fig1 = px.pie(
                            chart_data,
                            names="Sentiment",
                            values="Count",
                            hole=0.55,
                            color="Sentiment",
                            color_discrete_map={
                                "Positive": "#16a34a",
                                "Negative": "#dc2626",
                                "Neutral": "#f59e0b"
                            },
                            title="Sentiment Distribution"
                        )

                        fig1.update_layout(
                            height=300,
                            margin=dict(
                                l=10, r=10, t=45, b=10
                            ),
                            paper_bgcolor="white"
                        )

                        st.plotly_chart(
                            fig1,
                            use_container_width=True
                        )

                    with chart2:

                        fig2 = px.bar(
                            chart_data,
                            x="Sentiment",
                            y="Count",
                            color="Sentiment",
                            text="Count",
                            color_discrete_map={
                                "Positive": "#16a34a",
                                "Negative": "#dc2626",
                                "Neutral": "#f59e0b"
                            },
                            title="Sentiment Count"
                        )

                        fig2.update_layout(
                            height=300,
                            margin=dict(
                                l=10, r=10, t=45, b=10
                            ),
                            showlegend=False,
                            plot_bgcolor="white",
                            paper_bgcolor="white"
                        )

                        st.plotly_chart(
                            fig2,
                            use_container_width=True
                        )

                    # Result table

                    with st.expander("View Prediction Table"):

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                    # Download buttons

                    st.markdown("### Download Results")

                    d1, d2 = st.columns(2)

                    with d1:

                        st.download_button(
                            "⬇ Download CSV",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="sentiment_results.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

                    with d2:

                        st.download_button(
                            "⬇ Download Excel",
                            data=create_excel(results),
                            file_name="sentiment_results.xlsx",
                            mime=(
                                "application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet"
                            ),
                            use_container_width=True
                        )

        except Exception as error:

            st.error("Unable to process the uploaded file.")

            st.exception(error)


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div class="footer">
     Sentiment Analysis | NLP + TF-IDF + Logistic Regression
</div>
""", unsafe_allow_html=True)