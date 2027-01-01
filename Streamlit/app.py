import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# 1. Page Configuration (Edge-to-Edge Dark Portfolio Layout)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# 2. Portfolio-Matched Dark Theme CSS (#0D1017 / #131722 / #E0A93B)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Hide default Streamlit chrome & sidebar */
        #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
        section[data-testid="stSidebar"] { display: none; }

        /* Smooth scroll for top navigation links */
        html { scroll-behavior: smooth; }

        /* Edge-to-edge deep obsidian background */
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #0D1017;
            color: #E5E7EB;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .block-container {
            max-width: 100% !important;
            padding-left: 3.5rem !important;
            padding-right: 3.5rem !important;
            padding-top: 1.2rem !important;
            padding-bottom: 4rem !important;
        }

        /* Top Navigation Bar (Edge-to-Edge) */
        .top-nav {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #111520;
            border: 1px solid #1E2433;
            border-radius: 12px;
            padding: 0.75rem 1.5rem;
            margin-bottom: 2.2rem;
            width: 100%;
        }
        .nav-brand {
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #F3F4F6;
            text-transform: uppercase;
        }
        .nav-brand span { color: #E0A93B; }
        .nav-links {
            display: flex;
            gap: 0.65rem;
            flex-wrap: wrap;
        }
        .nav-btn {
            background-color: #1A1F2E;
            color: #E5E7EB !important;
            border: 1px solid #262D40;
            border-radius: 8px;
            padding: 0.48rem 1.05rem;
            font-size: 0.88rem;
            font-weight: 600;
            text-decoration: none !important;
            transition: all 0.2s ease;
        }
        .nav-btn:hover {
            border-color: #E0A93B;
            color: #E0A93B !important;
            background-color: #1F2638;
        }

        /* Portfolio Cards (HTML cards & Streamlit bordered containers) */
        .portfolio-card {
            background-color: #131722;
            border: 1px solid #222838;
            border-radius: 16px;
            padding: 2.2rem 2.4rem;
            margin-bottom: 1.5rem;
            width: 100%;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #131722 !important;
            border: 1px solid #222838 !important;
            border-radius: 16px !important;
            padding: 2.0rem 2.3rem !important;
        }

        /* Gold status pill & section kickers */
        .status-pill {
            display: inline-block;
            background-color: rgba(224, 169, 59, 0.08);
            border: 1px solid rgba(224, 169, 59, 0.35);
            color: #E0A93B;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            text-transform: uppercase;
            margin-bottom: 1.1rem;
        }
        .kicker {
            color: #E0A93B;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            font-size: 2.45rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.01em;
            margin: 0.2rem 0 0.8rem 0;
        }
        .hero-tagline {
            font-size: 1.08rem;
            font-weight: 600;
            color: #F3F4F6;
            margin-bottom: 0.5rem;
        }
        .body-text {
            font-size: 0.96rem;
            line-height: 1.7;
            color: #9CA3AF;
            max-width: 920px;
        }

        /* Hero action pills */
        .hero-pills {
            display: flex;
            gap: 0.7rem;
            flex-wrap: wrap;
            margin-top: 1.5rem;
        }
        .hero-pill-link {
            background-color: #181D2B;
            color: #E5E7EB !important;
            border: 1px solid #2A3247;
            border-radius: 999px;
            padding: 0.5rem 1.2rem;
            font-size: 0.86rem;
            font-weight: 600;
            text-decoration: underline !important;
            text-underline-offset: 3px;
            transition: all 0.2s ease;
        }
        .hero-pill-link:hover {
            border-color: #E0A93B;
            color: #E0A93B !important;
        }

        /* Section headers & dividers */
        .section-divider {
            border: none;
            border-top: 1px solid #1E2433;
            margin: 2.6rem 0 2.0rem 0;
        }
        .section-heading {
            font-size: 1.65rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0.1rem 0 1.3rem 0;
        }

        /* Timeline rows inside About card */
        .timeline-row {
            display: flex;
            gap: 2.2rem;
            padding: 0.75rem 0;
            align-items: flex-start;
        }
        .timeline-tag {
            min-width: 95px;
            color: #E0A93B;
            font-size: 0.85rem;
            font-weight: 700;
            padding-top: 0.1rem;
        }
        .timeline-title {
            color: #F3F4F6;
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .timeline-sub {
            color: #9CA3AF;
            font-size: 0.88rem;
        }

        /* Toolkit pill tags */
        .pill-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
        }
        .tool-pill {
            background-color: #181D2B;
            border: 1px solid #252C3E;
            color: #E5E7EB;
            border-radius: 999px;
            padding: 0.48rem 1.05rem;
            font-size: 0.86rem;
            font-weight: 600;
        }
        .tool-pill-highlight {
            background-color: rgba(224, 169, 59, 0.10);
            border: 1px solid rgba(224, 169, 59, 0.45);
            color: #E0A93B;
            border-radius: 999px;
            padding: 0.48rem 1.05rem;
            font-size: 0.86rem;
            font-weight: 600;
        }

        /* How-to-use guide banner inside Working Model */
        .how-to-box {
            background: linear-gradient(90deg, rgba(224, 169, 59, 0.09) 0%, rgba(24, 29, 43, 0.9) 100%);
            border: 1px solid #262E42;
            border-left: 4px solid #E0A93B;
            border-radius: 10px;
            padding: 1.0rem 1.3rem;
            margin-bottom: 1.5rem;
        }
        .how-to-title {
            color: #E0A93B;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .how-to-text {
            color: #D1D5DB;
            font-size: 0.90rem;
            line-height: 1.6;
            margin: 0;
        }

        /* Engine sub-panel titles */
        .panel-label {
            color: #F3F4F6;
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin-bottom: 0.8rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #222838;
        }

        /* Verdict & Ready Boxes */
        .verdict-fraud {
            background: linear-gradient(135deg, rgba(139, 38, 53, 0.35) 0%, rgba(24, 29, 43, 0.95) 100%);
            border: 1px solid #A83244;
            border-left: 5px solid #F87171;
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 0.9rem;
        }
        .verdict-legit {
            background: linear-gradient(135deg, rgba(34, 92, 68, 0.30) 0%, rgba(24, 29, 43, 0.95) 100%);
            border: 1px solid #2F7D5C;
            border-left: 5px solid #4ADE80;
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 0.9rem;
        }
        .ready-box {
            background-color: #181D2B;
            border: 1px dashed #2E374F;
            border-radius: 12px;
            padding: 3.1rem 1.6rem;
            text-align: center;
        }

        /* SHAP Driver rows */
        .driver-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #181D2B;
            border: 1px solid #232A3C;
            border-radius: 8px;
            padding: 0.55rem 0.9rem;
            margin-bottom: 0.45rem;
            font-size: 0.87rem;
        }
        .driver-name {
            color: #F3F4F6;
            font-family: 'Consolas', monospace;
            font-weight: 600;
        }
        .badge-up {
            background-color: rgba(248, 113, 113, 0.14);
            color: #F87171;
            border: 1px solid rgba(248, 113, 113, 0.35);
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .badge-down {
            background-color: rgba(74, 222, 128, 0.12);
            color: #4ADE80;
            border: 1px solid rgba(74, 222, 128, 0.32);
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 700;
        }

        /* KPI Boxes */
        .kpi-card {
            background-color: #181D2B;
            border: 1px solid #262D40;
            border-radius: 10px;
            padding: 1.0rem 1rem;
            text-align: center;
        }
        .kpi-label {
            color: #9CA3AF;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .kpi-value {
            color: #FFFFFF;
            font-size: 1.35rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
        .kpi-gold { color: #E0A93B; }

        /* Dark-style Streamlit native inputs & buttons */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: #181D2B !important;
            border-color: #2A3247 !important;
            color: #F3F4F6 !important;
        }
        label, .stMarkdown p, .stMarkdown li {
            color: #D1D5DB !important;
        }
        .stButton > button {
            background-color: #1A1F2E !important;
            color: #E0A93B !important;
            border: 1px solid #E0A93B !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 0.6rem 1.4rem !important;
            transition: all 0.2s ease !important;
        }
        .stButton > button:hover {
            background-color: #E0A93B !important;
            color: #0D1017 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 3. Load Trained Model, Metadata & Frequency Maps (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("Models/fraud_lgbm_model.joblib")
    metadata = joblib.load("Models/model_metadata.joblib")
    freq_maps = joblib.load("Processed_Data/freq_maps.joblib")
    return model, metadata, freq_maps


try:
    model, metadata, freq_maps = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Missing required artifact: `{e.filename}`. "
        "Please launch with `streamlit run Streamlit\\app.py` from `P:\\Mini_project_new`."
    )
    st.stop()

FEATURE_NAMES = metadata["feature_names"]
OPTIMAL_THRESHOLD = float(metadata["optimal_threshold"])
MODEL_METRICS = metadata["metrics"]

CAT_MEAN_AMT = {
    "entertainment": 64.0, "food_dining": 51.0, "gas_transport": 63.0,
    "grocery_net": 54.0, "grocery_pos": 116.0, "health_fitness": 54.0,
    "home": 58.0, "kids_pets": 57.0, "misc_net": 81.0, "misc_pos": 62.0,
    "personal_care": 48.0, "shopping_net": 88.0, "shopping_pos": 79.0,
    "travel": 111.0,
}
CATEGORIES = sorted(CAT_MEAN_AMT.keys())


def build_feature_row(amt, category, hour, card_amt_sum_24h):
    # Clean realistic defaults for background attributes
    day_of_week, month, age, gender, state, city_pop = 3, 6, 40, "F", "NY", 20000
    card_hist_mean_amt, card_prior_txn_count = 67.67, 150

    is_weekend = int(day_of_week in [5, 6])
    is_late_night = int(hour >= 22 or hour <= 3)
    hour_sin = float(np.sin(2 * np.pi * hour / 24.0))
    hour_cos = float(np.cos(2 * np.pi * hour / 24.0))
    month_sin = float(np.sin(2 * np.pi * month / 12.0))
    month_cos = float(np.cos(2 * np.pi * month / 12.0))

    gender_m = int(gender == "M")
    log_amt = float(np.log1p(amt))
    is_online_category = int(category.endswith("_net"))
    is_first_card_txn = 0

    # Derive realistic velocity indicators from 24h spend vs. current amount
    card_amt_sum_24h = max(card_amt_sum_24h, amt)
    high_velocity = card_amt_sum_24h >= max(1000.0, amt * 1.8)
    mins_since_last_txn = 25.0 if high_velocity else 240.0
    log_mins_since_last_txn = float(np.log1p(mins_since_last_txn))
    is_rapid_txn_30m = int(mins_since_last_txn <= 30.0)

    card_txn_count_1h = 2 if high_velocity else 1
    card_amt_sum_1h = max(amt, card_amt_sum_24h * 0.55) if high_velocity else amt
    card_txn_count_6h = 3 if high_velocity else 2
    card_amt_sum_6h = min(max(card_amt_sum_1h, card_amt_sum_24h * 0.75), card_amt_sum_24h)
    card_txn_count_24h = 6 if high_velocity else 4

    amt_to_card_mean_ratio = float(amt / (card_hist_mean_amt + 1e-5))
    amt_diff_from_card_mean = float(amt - card_hist_mean_amt)
    amt_to_cat_mean_ratio = float(amt / CAT_MEAN_AMT.get(category, 70.0))
    late_night_x_log_amt = float(is_late_night * log_amt)

    state_map = freq_maps.get("state", {})
    job_map = freq_maps.get("job", {})
    merchant_map = freq_maps.get("merchant", {})

    state_freq = float(state_map.get(state, np.median(list(state_map.values())) if state_map else 0.02))
    job_freq = float(np.median(list(job_map.values())) if job_map else 0.002)
    merchant_freq = float(np.median(list(merchant_map.values())) if merchant_map else 0.0015)

    row = {
        "amt": amt, "city_pop": city_pop, "hour": hour, "day_of_week": day_of_week,
        "month": month, "is_weekend": is_weekend, "is_late_night": is_late_night,
        "hour_sin": hour_sin, "hour_cos": hour_cos, "month_sin": month_sin, "month_cos": month_cos,
        "age": age, "gender_M": gender_m, "log_amt": log_amt,
        "is_online_category": is_online_category, "mins_since_last_txn": mins_since_last_txn,
        "is_first_card_txn": is_first_card_txn, "log_mins_since_last_txn": log_mins_since_last_txn,
        "is_rapid_txn_30m": is_rapid_txn_30m, "card_txn_count_1h": card_txn_count_1h,
        "card_amt_sum_1h": card_amt_sum_1h, "card_txn_count_6h": card_txn_count_6h,
        "card_amt_sum_6h": card_amt_sum_6h, "card_txn_count_24h": card_txn_count_24h,
        "card_amt_sum_24h": card_amt_sum_24h, "card_hist_mean_amt": card_hist_mean_amt,
        "amt_to_card_mean_ratio": amt_to_card_mean_ratio,
        "amt_diff_from_card_mean": amt_diff_from_card_mean,
        "amt_to_cat_mean_ratio": amt_to_cat_mean_ratio,
        "late_night_x_log_amt": late_night_x_log_amt,
        "card_prior_txn_count": card_prior_txn_count,
        "state_freq": state_freq, "job_freq": job_freq, "merchant_freq": merchant_freq,
    }
    for cat in CATEGORIES:
        row[f"cat_{cat}"] = 1 if cat == category else 0

    df_row = pd.DataFrame([row]).reindex(columns=FEATURE_NAMES, fill_value=0.0).astype(np.float32)
    return df_row, row


# -----------------------------------------------------------------------------
# 4. TOP NAVIGATION BAR (Edge-to-Edge Portfolio Style)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="top-nav">
        <div class="nav-brand">FRAUD<span>SHIELD</span> // ML SYSTEM</div>
        <div class="nav-links">
            <a class="nav-btn" href="#about">About</a>
            <a class="nav-btn" href="#tools">Tools</a>
            <a class="nav-btn" href="#working-model">Working Model</a>
            <a class="nav-btn" href="#benchmarks">Benchmarks</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 5. HERO CARD (Edge-to-Edge)
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="portfolio-card">
        <div class="status-pill">● LIVE PRODUCTION MODEL — LIGHTGBM ({MODEL_METRICS['PR-AUC']:.4f} PR-AUC)</div>
        <div class="kicker">MACHINE LEARNING PROJECT</div>
        <div class="hero-title">CREDIT CARD FRAUD DETECTION.</div>
        <div class="hero-tagline">Real-time behavioral & temporal anomaly detection at scale.</div>
        <div class="body-text">
            End-to-end fraud detection system trained on <strong>1.85M+ credit card transactions</strong>
            (Sparkov dataset) with severe <strong>171.8 : 1</strong> class imbalance. Built with 48 leak-free
            behavioral, rolling-velocity, and temporal features, achieving <strong>{MODEL_METRICS['ROC-AUC']:.4f} ROC-AUC</strong>,
            <strong>{MODEL_METRICS['PR-AUC']:.4f} PR-AUC</strong>, <strong>{MODEL_METRICS['Precision']*100:.2f}% Precision</strong>,
            and <strong>{MODEL_METRICS['Recall']*100:.2f}% Recall</strong> with just <strong>0.02%</strong> false alarms on 555,719 unseen transactions.
        </div>
        <div class="hero-pills">
            <a class="hero-pill-link" href="#working-model">Launch Working Model</a>
            <a class="hero-pill-link" href="#about">About Project</a>
            <a class="hero-pill-link" href="#tools">Tools Used</a>
            <a class="hero-pill-link" href="#benchmarks">Model Benchmarks</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 01 / ABOUT (Edge-to-Edge Card)
# =============================================================================
st.markdown('<hr class="section-divider"><div id="about"></div>', unsafe_allow_html=True)
st.markdown('<div class="kicker">01 / ABOUT</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">About this project</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="portfolio-card">
        <div class="body-text" style="margin-bottom: 1.5rem;">
            Financial fraud costs billions annually, yet fraudulent transactions make up less than <strong>0.6%</strong>
            of real-world card volume. This project solves that extreme class-imbalance challenge without data leakage by
            combining strict chronological train/test separation (Jan 2019 – Jun 2020 train vs. Jun – Dec 2020 test)
            with behavioral velocity features that mirror how real banking fraud engines operate in production.
        </div>
        <div class="timeline-row">
            <div class="timeline-tag">Stage 01</div>
            <div>
                <div class="timeline-title">Data Cleaning & Temporal Integrity</div>
                <div class="timeline-sub">Combined 1,852,394 transactions (1.29M train / 555K test), verified zero nulls/duplicates, removed raw PII, stripped artificial merchant prefixes, and enforced strict chronological order.</div>
            </div>
        </div>
        <div class="timeline-row">
            <div class="timeline-tag">Stage 02</div>
            <div>
                <div class="timeline-title">Exploratory Data Analysis (Train-Only)</div>
                <div class="timeline-sub">Uncovered an 18.1x late-night fraud surge (22:00–03:59), an 8x higher median fraud amount ($396.50 vs. $47.28), 69.5% concentration in 4 merchant categories, and 3.4x faster burst velocity on compromised cards.</div>
            </div>
        </div>
        <div class="timeline-row">
            <div class="timeline-tag">Stage 03</div>
            <div>
                <div class="timeline-title">Leak-Free Feature Engineering & Preprocessing</div>
                <div class="timeline-sub">Engineered 29 past-only features (1h/6h/24h rolling card spend & counts, card/category spend ratios, late-night × log-amount interaction), applied train-only frequency/one-hot encoding, and cut RAM usage by 49%.</div>
            </div>
        </div>
        <div class="timeline-row">
            <div class="timeline-tag">Stage 04</div>
            <div>
                <div class="timeline-title">Model Benchmarking, GPU Acceleration & Deployment</div>
                <div class="timeline-sub">Benchmarked Logistic Regression, Random Forest, NVIDIA CUDA XGBoost, and stabilized LightGBM; tuned LightGBM's decision threshold to 0.1016 (0.9402 F1) and deployed this interactive real-time scoring app.</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 02 / TOOLS (Edge-to-Edge Card)
# =============================================================================
st.markdown('<hr class="section-divider"><div id="tools"></div>', unsafe_allow_html=True)
st.markdown('<div class="kicker">02 / TOOLS</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Project toolkit</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="portfolio-card">
        <div class="pill-grid">
            <span class="tool-pill-highlight">Python</span>
            <span class="tool-pill-highlight">LightGBM</span>
            <span class="tool-pill-highlight">XGBoost (CUDA GPU)</span>
            <span class="tool-pill-highlight">Scikit-learn</span>
            <span class="tool-pill-highlight">Streamlit</span>
            <span class="tool-pill-highlight">Pandas</span>
            <span class="tool-pill-highlight">NumPy</span>
            <span class="tool-pill-highlight">Matplotlib</span>
            <span class="tool-pill-highlight">Seaborn</span>
            <span class="tool-pill-highlight">Joblib</span>
            <span class="tool-pill-highlight">Jupyter Notebook</span>
            <span class="tool-pill-highlight">Random Forest</span>
            <span class="tool-pill-highlight">Logistic Regression</span>
            <span class="tool-pill-highlight">Threshold Optimization</span>
            <span class="tool-pill-highlightzz
            ">HTML / CSS</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 03 / WORKING MODEL (Inside Edge-to-Edge Hero-Style Card)
# =============================================================================
st.markdown('<hr class="section-divider"><div id="working-model"></div>', unsafe_allow_html=True)
st.markdown('<div class="kicker">03 / WORKING MODEL</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Live Fraud Detection Engine</div>', unsafe_allow_html=True)

with st.container(border=True):
    # Clean 3-line How-to-Use guide inside the model box
    st.markdown(
        f"""
        <div class="how-to-box">
            <div class="how-to-title">ℹ️ How to Use This Model</div>
            <p class="how-to-text">
                <strong>1. Input:</strong> Enter a transaction's dollar amount, merchant category, hour of the day (0–23), and total 24-hour card spend.<br>
                <strong>2. Predict:</strong> Click <strong>Check Transaction</strong> — the app derives all 48 temporal and rolling-velocity features and scores them with our trained LightGBM model.<br>
                <strong>3. Decision:</strong> Any transaction scoring at or above the F1-optimal cutoff (<strong>{OPTIMAL_THRESHOLD*100:.2f}%</strong>) triggers a Fraud Alert, alongside real-time SHAP feature drivers showing why.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_in, col_out = st.columns([1.05, 1.0], gap="large")

    with col_in:
        st.markdown('<div class="panel-label">Transaction Parameters</div>', unsafe_allow_html=True)

        r1_c1, r1_c2 = st.columns(2)
        amt = r1_c1.number_input("Transaction Amount ($)", min_value=1.0, max_value=30000.0, value=120.0, step=10.0)
        category = r1_c2.selectbox("Merchant Category", CATEGORIES, index=CATEGORIES.index("shopping_net"))

        r2_c1, r2_c2 = st.columns(2)
        hour = r2_c1.slider("Transaction Hour (0–23)", 0, 23, 14)
        card_amt_sum_24h = r2_c2.number_input("Total Spent in Last 24 Hours ($)", min_value=1.0, max_value=50000.0, value=250.0, step=50.0)

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        check_clicked = st.button("🔍 Check Transaction", use_container_width=True)

    # Run prediction + exact built-in LightGBM TreeSHAP feature contributions
    if check_clicked:
        X_single, _ = build_feature_row(
            amt=amt,
            category=category,
            hour=hour,
            card_amt_sum_24h=card_amt_sum_24h,
        )
        fraud_prob = float(model.predict_proba(X_single)[0, 1])

        # Exact per-feature SHAP contributions (last value is the base bias)
        contribs = model.predict(X_single, pred_contrib=True)[0][:-1]
        top_drivers = (
            pd.DataFrame({"Feature": FEATURE_NAMES, "Impact": contribs})
            .assign(AbsImpact=lambda d: d["Impact"].abs())
            .sort_values("AbsImpact", ascending=False)
            .head(4)
        )

        st.session_state.last_result = {
            "fraud_prob": fraud_prob,
            "is_fraud": fraud_prob >= OPTIMAL_THRESHOLD,
            "top_drivers": top_drivers,
        }

    with col_out:
        st.markdown('<div class="panel-label">Model Prediction & Explainability</div>', unsafe_allow_html=True)

        if "last_result" not in st.session_state:
            st.markdown(
                """
                <div class="ready-box">
                    <div class="kicker">AWAITING INPUT</div>
                    <div style="color:#9CA3AF; font-size:0.95rem; margin-top:0.35rem;">
                        Set the 4 transaction inputs on the left and click
                        <strong style="color:#E0A93B;">Check Transaction</strong> to run a live prediction.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            res = st.session_state.last_result
            fraud_prob = res["fraud_prob"]

            if res["is_fraud"]:
                st.markdown(
                    f"""
                    <div class="verdict-fraud">
                        <div style="color:#F87171; font-size:0.76rem; font-weight:700; letter-spacing:0.08em;">HIGH RISK DETECTED</div>
                        <div style="color:#FFFFFF; font-size:1.35rem; font-weight:800; margin-top:0.2rem;">🚨 FRAUD ALERT — BLOCK / VERIFY</div>
                        <div style="color:#E5E7EB; font-size:0.94rem; margin-top:0.4rem;">
                            Fraud Probability: <strong style="color:#F87171;">{fraud_prob*100:.2f}%</strong>
                            &nbsp;|&nbsp; Decision Cutoff: {OPTIMAL_THRESHOLD*100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-legit">
                        <div style="color:#4ADE80; font-size:0.76rem; font-weight:700; letter-spacing:0.08em;">LOW RISK VERIFIED</div>
                        <div style="color:#FFFFFF; font-size:1.35rem; font-weight:800; margin-top:0.2rem;">✅ LEGITIMATE — APPROVE</div>
                        <div style="color:#E5E7EB; font-size:0.94rem; margin-top:0.4rem;">
                            Fraud Probability: <strong style="color:#4ADE80;">{fraud_prob*100:.2f}%</strong>
                            &nbsp;|&nbsp; Decision Cutoff: {OPTIMAL_THRESHOLD*100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(min(max(fraud_prob, 0.0), 1.0))

            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            st.markdown('<div class="kicker" style="margin-bottom:0.55rem;">TOP SHAP FEATURE DRIVERS</div>', unsafe_allow_html=True)
            for _, row in res["top_drivers"].iterrows():
                badge_cls = "badge-up" if row["Impact"] > 0 else "badge-down"
                arrow = "▲ Risk Up" if row["Impact"] > 0 else "▼ Risk Down"
                st.markdown(
                    f"""
                    <div class="driver-row">
                        <span class="driver-name">{row['Feature']}</span>
                        <span class="{badge_cls}">{arrow} ({row['Impact']:+.2f})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# =============================================================================
# 04 / BENCHMARKS (Inside Edge-to-Edge Card)
# =============================================================================
st.markdown('<hr class="section-divider"><div id="benchmarks"></div>', unsafe_allow_html=True)
st.markdown('<div class="kicker">04 / BENCHMARKS</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">Model Evaluation Summary</div>', unsafe_allow_html=True)

with st.container(border=True):
    b_k1, b_k2, b_k3, b_k4 = st.columns(4)
    b_k1.markdown(f'<div class="kpi-card"><div class="kpi-label">PR-AUC (Primary)</div><div class="kpi-value kpi-gold">{MODEL_METRICS["PR-AUC"]:.4f}</div></div>', unsafe_allow_html=True)
    b_k2.markdown(f'<div class="kpi-card"><div class="kpi-label">ROC-AUC</div><div class="kpi-value">{MODEL_METRICS["ROC-AUC"]:.4f}</div></div>', unsafe_allow_html=True)
    b_k3.markdown(f'<div class="kpi-card"><div class="kpi-label">F1-Score (Tuned)</div><div class="kpi-value kpi-gold">{MODEL_METRICS["F1-Score"]:.4f}</div></div>', unsafe_allow_html=True)
    b_k4.markdown(f'<div class="kpi-card"><div class="kpi-label">False Alarm Rate</div><div class="kpi-value">0.02%</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    benchmark_df = pd.DataFrame([
        {"Model": "LightGBM (Champion @ 0.1016)", "ROC-AUC": 0.9994, "PR-AUC": 0.9742, "Precision": 0.9539, "Recall": 0.9268, "F1-Score": 0.9402, "Train Time (s)": 37.5},
        {"Model": "XGBoost (NVIDIA GPU @ 0.6190)", "ROC-AUC": 0.9994, "PR-AUC": 0.9735, "Precision": 0.9635, "Recall": 0.9100, "F1-Score": 0.9360, "Train Time (s)": 17.1},
        {"Model": "Random Forest (Default @ 0.50)", "ROC-AUC": 0.9984, "PR-AUC": 0.9314, "Precision": 0.7389, "Recall": 0.9221, "F1-Score": 0.8204, "Train Time (s)": 156.7},
        {"Model": "Logistic Regression (Baseline)", "ROC-AUC": 0.9875, "PR-AUC": 0.3227, "Precision": 0.1684, "Recall": 0.9161, "F1-Score": 0.2845, "Train Time (s)": 5.7},
    ])
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)