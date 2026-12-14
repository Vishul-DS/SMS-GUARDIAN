import streamlit as st
import sys
from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SMS-GUARDIAN | Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. IMPORT PREDICTION MODULE
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

MODULE_DIR = PROJECT_DIR / "modules"

sys.path.insert(0, str(MODULE_DIR))

from prediction import predict_sms


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "total_checked" not in st.session_state:
    st.session_state.total_checked = 0

if "spam_count" not in st.session_state:
    st.session_state.spam_count = 0

if "ham_count" not in st.session_state:
    st.session_state.ham_count = 0


# --------------------------------------------------
# 4. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #60a5fa;
    margin-bottom: 0px;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    color: #e2e8f0;
    font-size: 23px;
    font-weight: 700;
}

.info-card {
    background: linear-gradient(135deg, #172554, #1e3a5f);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    margin-bottom: 15px;
}

.result-spam {
    background-color: #451a1a;
    border: 1px solid #ef4444;
    padding: 22px;
    border-radius: 14px;
    color: #fecaca;
    font-size: 20px;
    font-weight: bold;
}

.result-ham {
    background-color: #123524;
    border: 1px solid #22c55e;
    padding: 22px;
    border-radius: 14px;
    color: #bbf7d0;
    font-size: 20px;
    font-weight: bold;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🛡️ SMS-GUARDIAN")

    st.caption("Intelligent SMS Security System")

    st.divider()

    st.markdown("### 📌 Navigation")

    page = st.radio(
        "Select Page",
        [
            "SMS Analyzer",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### 🤖 Model Information")

    st.write("**Algorithm:** LinearSVC")

    st.write("**Feature Extraction:** TF-IDF")

    st.write("**Feature Count:** 3000")

    st.write("**F1-Score:** 95.24%")

    st.divider()

    st.caption(
        "Built using Python, Scikit-learn and Streamlit."
    )


# --------------------------------------------------
# 6. HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🛡️ SMS-GUARDIAN</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent SMS Spam Detection & Protection System'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. SMS ANALYZER PAGE
# --------------------------------------------------

if page == "SMS Analyzer":

    st.markdown(
        '<div class="section-title">'
        '🔍 Analyze Your SMS'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Check whether a message is Spam or Ham "
        "using our trained Machine Learning model."
    )

    st.divider()

    # Sample messages

    sample_messages = {
        "Select an example": "",
        "Spam Example": (
            "Congratulations! You have won a free prize. "
            "Call now to claim your reward!"
        ),
        "Ham Example": (
            "Hey, are we meeting today?"
        ),
        "Promotional Example": (
            "URGENT! You have been selected for a "
            "cash prize. Reply WIN now!"
        )
    }

    selected_example = st.selectbox(
        "🧪 Try a sample SMS",
        list(sample_messages.keys())
    )

    if st.button("Use Sample Message"):

        st.session_state.sms_input = (
            sample_messages[selected_example]
        )

    # Message input

    message = st.text_area(
        "✉️ Enter your SMS message",
        height=180,
        placeholder="Paste or type your SMS message here...",
        key="sms_input"
    )

    # Message statistics

    char_count = len(message)

    word_count = len(message.split())

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Characters", char_count)

    with col2:
        st.metric("Words", word_count)

    with col3:
        st.metric(
            "Model",
            "LinearSVC"
        )

    st.write("")

    # Buttons

    col1, col2 = st.columns(2)

    with col1:

        analyze = st.button(
            "🔍 Analyze Message",
            use_container_width=True,
            type="primary"
        )

    with col2:

        clear = st.button(
        "🗑️ Clear Message",
        use_container_width=True,
        on_click=lambda: st.session_state.update({"sms_input": ""})
        )

    # Prediction

    if analyze:

        if not message.strip():

            st.warning(
                "Please enter an SMS message before analysis."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing message..."
                ):

                    prediction = predict_sms(message)

                st.divider()

                st.markdown(
                    "### 📊 Analysis Result"
                )

                if prediction == "Spam":

                    st.markdown(
                        '<div class="result-spam">'
                        '🚨 SPAM MESSAGE DETECTED!'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.warning(
                        "This message has been classified "
                        "as Spam. Avoid clicking suspicious "
                        "links or sharing personal information."
                    )

                    st.session_state.spam_count += 1

                else:

                    st.markdown(
                        '<div class="result-ham">'
                        '✅ HAM MESSAGE DETECTED!'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.success(
                        "This message has been classified "
                        "as Ham. Still, remain cautious with "
                        "unexpected links and requests."
                    )

                    st.session_state.ham_count += 1

                st.session_state.total_checked += 1

                st.session_state.history.insert(
                    0,
                    {
                        "Message": message,
                        "Prediction": prediction,
                        "Time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }
                )

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )


# --------------------------------------------------
# 8. PREDICTION HISTORY PAGE
# --------------------------------------------------

elif page == "Prediction History":

    st.markdown("## 📜 Prediction History")

    st.write(
        "Review messages analyzed during this session."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Checked",
        st.session_state.total_checked
    )

    col2.metric(
        "Spam Detected",
        st.session_state.spam_count
    )

    col3.metric(
        "Ham Detected",
        st.session_state.ham_count
    )

    st.divider()

    if st.session_state.history:

        st.dataframe(
            st.session_state.history,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available yet."
        )


# --------------------------------------------------
# 9. ABOUT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.markdown("## ℹ️ About SMS-GUARDIAN")

    st.write(
        """
        SMS-GUARDIAN is a Machine Learning based
        SMS classification system designed to identify
        unwanted and potentially fraudulent messages.

        The application uses a trained TF-IDF and
        LinearSVC pipeline to classify messages into
        two categories:

        - Spam
        - Ham
        """
    )

    st.divider()

    st.markdown("### ⚙️ Technology Stack")

    st.write("- Python")

    st.write("- Scikit-learn")

    st.write("- TF-IDF Vectorization")

    st.write("- Linear Support Vector Classifier")

    st.write("- Streamlit")

    st.divider()

    st.markdown("### 📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "98.74%")

    col2.metric("Precision", "96.55%")

    col3.metric("Recall", "93.96%")

    st.caption(
        "Performance values are from the Section 11 "
        "evaluation results."
    )

    st.divider()

    st.warning(
        "Disclaimer: Machine Learning predictions are "
        "not guarantees. Always verify suspicious messages "
        "independently."
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown(
    '<div class="footer">'
    '🛡️ SMS-GUARDIAN | Intelligent SMS Security System'
    '<br>Powered by Machine Learning and Python'
    '</div>',
    unsafe_allow_html=True
)