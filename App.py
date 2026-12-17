import streamlit as st
import joblib
import pandas as pd
from datetime import datetime
from pathlib import Path

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("spam_model.pkl")
VECTORIZER_PATH = Path("tfidf_vectorizer.pkl")

# ------------------------------------------------------------
# Theme
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    :root { --ink:#e8eef8; --muted:#9aa9bf; --panel:#111d30; --line:#253650; --teal:#35d6c2; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: radial-gradient(circle at 80% 0%, #172d43 0%, #0a1424 42%, #08111e 100%); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(8,17,30,.82); }
    [data-testid="stSidebar"] { background:#0d192a; border-right:1px solid #203149; }
    [data-testid="stSidebar"] * { color:#dce7f5; }
    h1,h2,h3 { color:#f2f7ff !important; letter-spacing:-.03em; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:#b5c2d5; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#14243a,#101c2e); border:1px solid #2a3c56; padding:17px 18px; border-radius:16px; }
    [data-testid="stMetricLabel"] { color:#9eafc5 !important; }
    [data-testid="stMetricValue"] { color:#f4f8ff !important; }
    [data-testid="stMetricDelta"] { color:#5de0ce !important; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:rgba(17,29,48,.78); border:1px solid #263a55; border-radius:18px; }
    [data-testid="stTextArea"] textarea { background:#0b1728 !important; color:#f1f6ff !important; border:1px solid #314763 !important; border-radius:12px !important; }
    [data-testid="stTextArea"] textarea:focus { border-color:#35d6c2 !important; box-shadow:0 0 0 1px #35d6c2 !important; }
    .stButton > button, .stDownloadButton > button { background:linear-gradient(90deg,#20bfae,#35d6c2); color:#061722; border:0; border-radius:11px; font-weight:800; padding:.62rem 1.15rem; }
    .stButton > button:hover, .stDownloadButton > button:hover { background:#70eadb; color:#061722; border:0; }
    [data-testid="stDataFrame"] { border:1px solid #2a3c56; border-radius:12px; }
    [data-baseweb="tab-list"] { gap:8px; }
    [data-baseweb="tab"] { background:#132239; border-radius:10px 10px 0 0; }
    hr { border-color:#263a55; }
    .hero { padding:25px 28px; border:1px solid #2b4660; border-radius:20px; background:linear-gradient(115deg,rgba(22,47,69,.96),rgba(15,31,51,.9)); margin-bottom:22px; }
    .eyebrow { color:#54ddce; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:800; }
    .hero-title { color:#f4f8ff; font-size:2.05rem; font-weight:800; margin:.25rem 0 .45rem; }
    .hero-copy { color:#b4c4d8; font-size:1rem; margin:0; }
    .pill { display:inline-block; padding:5px 10px; border-radius:99px; background:#173b43; color:#6be5d5; font-size:.75rem; font-weight:800; }
    .result { padding:22px; border-radius:16px; border:1px solid #2b4660; background:#102039; }
    .result.spam { border-color:#8c4350; background:linear-gradient(135deg,#321e30,#1b2034); }
    .result.ham { border-color:#26766d; background:linear-gradient(135deg,#123b3b,#152b3d); }
    .result-label { font-size:1.45rem; font-weight:800; color:#f7fbff; margin-bottom:5px; }
    .small-muted { color:#aabbd0; font-size:.88rem; }
    .side-brand { padding:10px 2px 18px; }
    .side-brand-title { font-size:1.15rem; font-weight:800; color:#f5f8ff; }
    .side-brand-sub { color:#91a5bd; font-size:.78rem; }
    .status-dot { display:inline-block; width:8px; height:8px; background:#36d6a8; border-radius:50%; margin-right:7px; }
    .footer { color:#7f91aa; text-align:center; font-size:.78rem; padding:25px 0 5px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Model loading and session state
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        missing = [str(p) for p in (MODEL_PATH, VECTORIZER_PATH) if not p.exists()]
        raise FileNotFoundError("Missing required model file(s): " + ", ".join(missing))
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

for key, default in {
    "history": [],
    "activity_log": [],
    "last_prediction": None,
    "last_confidence": None,
    "last_message": "",
    "total_message": 0,
    "spam_count": 0,
    "safe_count": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

try:
    model, vectorizer = load_model()
    model_ready = True
    model_error = ""
except Exception as exc:
    model_ready = False
    model_error = str(exc)

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def is_spam_label(label):
    value = str(label).strip().lower()
    return value in {"spam", "1", "true", "junk"}


def classify_message(message):
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    spam = is_spam_label(prediction)
    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities)) * 100
    elif hasattr(model, "decision_function"):
        confidence = None
    label = "SPAM" if spam else "HAM"
    return label, confidence


def record_activity(message, label, confidence):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    confidence_text = f"{confidence:.1f}%" if confidence is not None else "N/A"
    record = {
        "Date & Time": now,
        "Message": message,
        "Prediction": label,
        "Confidence": confidence_text,
    }
    st.session_state.history.insert(0, record)
    st.session_state.activity_log.insert(0, f"{now} · {label} detected")
    st.session_state.last_prediction = label
    st.session_state.last_confidence = confidence
    st.session_state.last_message = message
    st.session_state.total_message += 1
    if label == "SPAM":
        st.session_state.spam_count += 1
    else:
        st.session_state.safe_count += 1


def page_header(eyebrow, title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<div class="hero-title">{title}</div><p class="hero-copy">{description}</p></div>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="side-brand-title">🛡️ AI SPAM DETECTOR</div>'
        '<div class="side-brand-sub">Intelligent message security</div></div>',
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["🏠 Dashboard", "🔍 Message Analysis", "📊 Analytics", "📜 History", "⚙️ About"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown('<span class="status-dot"></span>System interface ready', unsafe_allow_html=True)
    st.caption("Machine learning · TF-IDF · Naive Bayes")

# ------------------------------------------------------------
# Model availability warning
# ------------------------------------------------------------
if not model_ready:
    st.error("The trained model could not be loaded.")
    st.code(model_error)
    st.info(
        "Place **spam_model.pkl** and **tfidf_vectorizer.pkl** in the same folder as App.py. "
        "Filenames are case-sensitive when deployed to Streamlit Community Cloud."
    )
else:
    # Dashboard
    if page == "🏠 Dashboard":
        page_header("SECURITY OVERVIEW", "Your message security dashboard", "A clear overview of SMS screening activity and detected threats.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Messages scanned", st.session_state.total_message)
        c2.metric("Spam detected", st.session_state.spam_count)
        c3.metric("Legitimate messages", st.session_state.safe_count)
        rate = (st.session_state.spam_count / st.session_state.total_message * 100) if st.session_state.total_message else 0
        c4.metric("Spam rate", f"{rate:.1f}%")
        left, right = st.columns([1.35, 1])
        with left:
            with st.container(border=True):
                st.subheader("Latest screening")
                if st.session_state.last_prediction:
                    css_class = "spam" if st.session_state.last_prediction == "SPAM" else "ham"
                    symbol = "⚠️" if css_class == "spam" else "✓"
                    st.markdown(
                        f'<div class="result {css_class}"><div class="result-label">{symbol} {st.session_state.last_prediction}</div>'
                        f'<div class="small-muted">Most recent message classification</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(st.session_state.last_message[:220] + ("…" if len(st.session_state.last_message) > 220 else ""))
                else:
                    st.info("No messages have been screened in this session. Open Message Analysis to run your first check.")
        with right:
            with st.container(border=True):
                st.subheader("System status")
                st.markdown('<span class="status-dot"></span>Model loaded successfully', unsafe_allow_html=True)
                st.write("**Algorithm:** Naive Bayes")
                st.write("**Text features:** TF-IDF")
                st.write("**Task:** Binary text classification")
        with st.container(border=True):
            st.subheader("Recent activity")
            if st.session_state.activity_log:
                for item in st.session_state.activity_log[:6]:
                    st.write("• " + item)
            else:
                st.caption("Your recent screening activity will appear here.")

    # Message Analysis
    elif page == "🔍 Message Analysis":
        page_header("MESSAGE SCREENING", "Analyze a message", "Paste an SMS message below and let the trained model assess whether it looks like spam or a legitimate message.")
        with st.container(border=True):
            st.subheader("📩 Message content")
            with st.form("message_analysis_form", clear_on_submit=False):
                message = st.text_area(
                    "Enter or paste your SMS message",
                    value=st.session_state.last_message if st.session_state.last_message else "",
                    height=170,
                    placeholder="Example: Congratulations! You have won a free prize. Click here to claim...",
                )
                submitted = st.form_submit_button("🔍 Analyze message", use_container_width=True)
            if submitted:
                if not message.strip():
                    st.warning("Please enter a message before analyzing.")
                else:
                    try:
                        label, confidence = classify_message(message.strip())
                        record_activity(message.strip(), label, confidence)
                        st.session_state.last_confidence = confidence
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
            if st.session_state.last_prediction:
                label = st.session_state.last_prediction
                css_class = "spam" if label == "SPAM" else "ham"
                symbol = "⚠️" if label == "SPAM" else "✓"
                with st.container(border=True):
                    st.subheader("Analysis result")
                    st.markdown(
                        f'<div class="result {css_class}"><div class="result-label">{symbol} {label}</div>'
                        f'<div class="small-muted">{"This message was classified as potential unwanted or promotional content." if label == "SPAM" else "This message was classified as a legitimate message."}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if st.session_state.last_confidence is not None:
                        st.metric("Model confidence", f"{st.session_state.last_confidence:.1f}%")
                        st.progress(min(max(st.session_state.last_confidence / 100, 0), 1))
                    else:
                        st.caption("This model does not expose a probability-based confidence score.")
                    st.caption("Note: This is a machine-learning prediction, not a guarantee that a message is safe or harmful.")

    # Analytics
    elif page == "📊 Analytics":
        page_header("PERFORMANCE INSIGHTS", "Screening analytics", "Explore the distribution of spam and legitimate messages detected in this session.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total analyzed", st.session_state.total_message)
        c2.metric("Spam", st.session_state.spam_count)
        c3.metric("Ham", st.session_state.safe_count)
        if st.session_state.total_message:
            chart_data = pd.DataFrame(
                {"Message count": [st.session_state.spam_count, st.session_state.safe_count]},
                index=["Spam", "Ham"],
            )
            with st.container(border=True):
                st.subheader("Classification breakdown")
                st.bar_chart(chart_data, use_container_width=True)
            spam_rate = st.session_state.spam_count / st.session_state.total_message * 100
            st.write(f"**Spam proportion:** {spam_rate:.1f}% of messages analyzed in this session.")
        else:
            st.info("Analytics will appear after you analyze one or more messages.")

    # History
    elif page == "📜 History":
        page_header("SCREENING RECORDS", "Analysis history", "Review and export the messages analyzed during your current app session.")
        if st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(history_df, use_container_width=True, hide_index=True)
            csv_data = history_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download history as CSV", csv_data, "spam_detection_history.csv", "text/csv")
            if st.button("Clear session history", type="secondary"):
                st.session_state.history = []
                st.session_state.activity_log = []
                st.session_state.last_prediction = None
                st.session_state.last_confidence = None
                st.session_state.last_message = ""
                st.session_state.total_message = 0
                st.session_state.spam_count = 0
                st.session_state.safe_count = 0
                st.rerun()
            st.caption("History is stored in Streamlit session state and may reset when the session ends.")
        else:
            st.info("No analysis records yet. Analyze a message to start building your history.")

    # About
    elif page == "⚙️ About":
        page_header("ABOUT THIS PROJECT", "AI-powered SMS spam detection", "A machine-learning application that classifies text messages into spam and legitimate categories.")
        with st.container(border=True):
            st.subheader("How the system works")
            steps = [
                ("01", "Message input", "A user enters or pastes an SMS message."),
                ("02", "Text vectorization", "TF-IDF converts the text into numerical features."),
                ("03", "Model inference", "The trained Naive Bayes model evaluates those features."),
                ("04", "Classification", "The application displays a Spam or Ham prediction."),
            ]
            for number, heading, detail in steps:
                a, b = st.columns([0.16, 1])
                a.markdown(f"**{number}**")
                b.markdown(f"**{heading}**  \n{detail}")
                st.divider()
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader("Technology stack")
                for item in ["Python", "Scikit-learn", "TF-IDF", "Naive Bayes", "Pandas", "Streamlit", "Joblib"]:
                    st.write("• " + item)
        with c2:
            with st.container(border=True):
                st.subheader("Prediction categories")
                st.markdown('<div class="result ham"><div class="result-label">✓ HAM</div><div class="small-muted">Legitimate message</div></div>', unsafe_allow_html=True)
                st.write("")
                st.markdown('<div class="result spam"><div class="result-label">⚠️ SPAM</div><div class="small-muted">Potential unwanted message</div></div>', unsafe_allow_html=True)
        st.caption("The model and vectorizer are loaded from the local .pkl files. The app does not retrain the model.")

st.markdown('<div class="footer">AI Spam Detector · Intelligent Message Classification · 2026</div>', unsafe_allow_html=True)
