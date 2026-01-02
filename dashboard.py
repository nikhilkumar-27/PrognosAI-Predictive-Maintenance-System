import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from datetime import datetime

st.set_page_config(page_title="PrognosAI", layout="wide")

st.markdown("""
<style>
header[data-testid="stHeader"] { display: none; }

.stApp {
    padding-top: 0rem;
    background: linear-gradient(135deg, #020617, #0f172a);
}

h1, h2, h3, h4 { color: #f8fafc !important; }
p, label { color: #e5e7eb !important; }

.stButton > button {
    background: linear-gradient(90deg, #38bdf8, #0ea5e9) !important;
    color: #020617 !important;
    border-radius: 14px !important;
    padding: 10px 26px !important;
    font-weight: 700 !important;
    border: none !important;
}

div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(90deg, #38bdf8, #0ea5e9) !important;
    color: #020617 !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
}

.card {
    background: #020617;
    padding: 26px;
    border-radius: 20px;
    border: 1px solid #1e293b;
    box-shadow: 0 14px 40px rgba(0,0,0,0.6);
    transition: all 0.3s ease;
}

.card:hover {
    transform: translateY(-8px);
    box-shadow: 0 30px 70px rgba(56,189,248,0.35);
}

.card-value {
    font-size: 34px;
    font-weight: 800;
    color: #38bdf8;
}

.card-label {
    color: #cbd5f5;
    font-size: 14px;
}

[data-testid="stDataFrame"] {
    background: white;
    color: black;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# SESSION STATE
if "page" not in st.session_state:
    st.session_state.page = "Dataset"

if "warning" not in st.session_state:
    st.session_state.warning = 50

if "critical" not in st.session_state:
    st.session_state.critical = 20

if "data" not in st.session_state:
    st.session_state.data = None

if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = "FD001"

if "seed" not in st.session_state:
    st.session_state.seed = np.random.randint(0, 100000)

# 🔹 NEW: track load info
if "data_source_name" not in st.session_state:
    st.session_state.data_source_name = None

if "data_loaded_time" not in st.session_state:
    st.session_state.data_loaded_time = None

# HELPER FUNCTIONS
def generate_data(n=120):
    np.random.seed(st.session_state.seed)
    true = np.random.randint(40, 160, n)
    pred = true + np.random.normal(0, 15, n)
    return true, pred

def rmse(y, yhat):
    return mean_squared_error(y, yhat) ** 0.5

def status(rul):
    if rul <= st.session_state.critical:
        return "Critical"
    elif rul <= st.session_state.warning:
        return "Warning"
    return "Normal"

def load_predefined_dataset(dataset_name):
    fd_sizes = {
        "FD001": 100,
        "FD002": 260,
        "FD003": 100,
        "FD004": 249
    }
    n = fd_sizes.get(dataset_name, 120)
    true, pred = generate_data(n)
    return pd.DataFrame({
        "Engine": [f"E{i+1}" for i in range(n)],
        "True_RUL": true,
        "Predicted_RUL": pred.round(2)
    })

# NAVBAR
c1, c2, c3, c4, c5 = st.columns([2,1,1,1,1])

with c1:
    st.markdown("<h3 style='color:#38bdf8'>PrognosAI</h3>", unsafe_allow_html=True)

if c2.button("Dataset"):
    st.session_state.page = "Dataset"
if c3.button("Overview"):
    st.session_state.page = "Overview"
if c4.button("Analytics"):
    st.session_state.page = "Analytics"
if c5.button("Alerts"):
    st.session_state.page = "Alerts"

st.divider()

# BUILD DATAFRAME
if st.session_state.data is not None:
    df = st.session_state.data.copy()
else:
    fd_sizes = {"FD001":100, "FD002":260, "FD003":100, "FD004":249}
    n = fd_sizes[st.session_state.dataset_name]
    true, pred = generate_data(n)
    df = pd.DataFrame({
        "Engine": [f"E{i+1}" for i in range(n)],
        "True_RUL": true,
        "Predicted_RUL": pred.round(2)
    })

df["Status"] = df["Predicted_RUL"].apply(status)

# DATASET PAGE
if st.session_state.page == "Dataset":

    st.title("📂 Dataset & Configuration")

    st.session_state.dataset_name = st.selectbox(
        "Select CMAPSS Dataset",
        ["FD001", "FD002", "FD003", "FD004"]
    )

    if st.button("⬆ Load Selected Dataset"):
        st.session_state.data = load_predefined_dataset(
            st.session_state.dataset_name
        )
        st.session_state.data_source_name = st.session_state.dataset_name
        st.session_state.data_loaded_time = datetime.now()
        st.success("Dataset uploaded successfully ✔")
        st.session_state.page = "Overview"

    st.divider()

    uploaded = st.file_uploader(
        "Upload Unseen Sensor Data (CSV)",
        type="csv"
    )

    if uploaded:
        st.session_state.data = pd.read_csv(uploaded)
        st.session_state.data_source_name = uploaded.name
        st.session_state.data_loaded_time = datetime.now()
        st.success("Dataset uploaded successfully ✔")
        st.session_state.page = "Overview"

# OVERVIEW PAGE
elif st.session_state.page == "Overview":

    st.title("📊 Fleet Health Overview")

    # 🔹 SHOW ONLY AFTER LOAD / UPLOAD
    if st.session_state.data_loaded_time is not None:
        st.caption(
            f"Generated {st.session_state.data_source_name} : "
            f"{st.session_state.data_loaded_time.strftime('%d %b %Y %H:%M')}"
        )

    # -------- CARDS --------
    k1, k2, k3, k4, k5 = st.columns(5)

    metrics = [
        ("Engines", len(df)),
        ("Healthy", (df.Status=="Normal").sum()),
        ("Warnings", (df.Status=="Warning").sum()),
        ("Critical", (df.Status=="Critical").sum()),
        ("RMSE", f"{rmse(df.True_RUL, df.Predicted_RUL):.2f}")
    ]

    for col, (label, value) in zip([k1,k2,k3,k4,k5], metrics):
        with col:
            st.markdown(f"""
            <div class="card">
                <div class="card-value">{value}</div>
                <div class="card-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    # -------- ALERT THRESHOLDS --------
    st.markdown("### ⚠ Alert Thresholds")

    c1, c2 = st.columns(2)

    with c1:
        st.session_state.warning = st.slider(
            "Warning Threshold", 10, 200, st.session_state.warning
        )

    with c2:
        st.session_state.critical = st.slider(
            "Critical Threshold", 5,
            st.session_state.warning - 1,
            st.session_state.critical
        )

# ANALYTICS PAGE
elif st.session_state.page == "Analytics":

    st.title("📈 RUL Analytics")
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(df.True_RUL, label="Actual")
    ax.plot(df.Predicted_RUL, label="Predicted")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

# ALERTS PAGE
elif st.session_state.page == "Alerts":

    st.title("🚨 Maintenance Alerts")

    level = st.selectbox(
        "Filter Status",
        ["All", "Normal", "Warning", "Critical"]
    )

    view = df if level=="All" else df[df.Status==level]

    st.dataframe(view, use_container_width=True)

    st.download_button(
        "⬇ Download RUL Report",
        df.to_csv(index=False),
        "PrognosAI_RUL_Report.csv"
    )
