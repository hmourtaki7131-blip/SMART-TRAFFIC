# ============================================================
# SMART TRAFFIC - PROFESSIONAL INTERACTIVE DASHBOARD
# Remplacer tout le contenu de dashboard.py par ce code.
# Lancer apres main.py avec : streamlit run dashboard.py
# ============================================================

from pathlib import Path
import json
import warnings

import joblib
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ------------------------- CONFIGURATION -------------------------
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "smart_traffic_results"

DATA_FILE = RESULTS_DIR / "cleaned_traffic_data.csv"
REG_METRICS_FILE = RESULTS_DIR / "regression_metrics.csv"
CLASS_REPORT_FILE = RESULTS_DIR / "classification_report.csv"
CONFUSION_FILE = RESULTS_DIR / "confusion_matrix.csv"
SUMMARY_FILE = RESULTS_DIR / "project_summary.json"
CLASS_MODEL_FILE = RESULTS_DIR / "classification_model.joblib"

st.set_page_config(
    page_title="SMART TRAFFIC | AI Control Center",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- DESIGN CSS -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 12% 0%, rgba(22, 103, 184, .16), transparent 28%),
      linear-gradient(135deg, #07111f 0%, #0b1728 55%, #0d1b2e 100%);
    color: #edf4ff;
}
[data-testid="stHeader"] { background: rgba(7,17,31,0); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091525 0%, #101f33 100%);
    border-right: 1px solid rgba(125, 170, 220, .16);
}
[data-testid="stSidebar"] * { color: #eaf2ff !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px; }
.hero {
    padding: 28px 30px;
    border: 1px solid rgba(116,174,235,.24);
    border-radius: 22px;
    background: linear-gradient(115deg, rgba(18,52,88,.96), rgba(12,30,51,.92));
    box-shadow: 0 18px 50px rgba(0,0,0,.22);
    margin-bottom: 22px;
}
.eyebrow { color: #62c6ff; font-size: .76rem; font-weight: 800; letter-spacing: 2px; }
.hero h1 { color: #ffffff; font-size: 2.35rem; margin: 7px 0 5px 0; font-weight: 800; }
.hero p { color: #b7cce4; margin: 0; font-size: 1rem; }
.section-title {
    color: #f2f7ff; font-size: 1.22rem; font-weight: 750;
    margin: 18px 0 12px 0;
}
.metric-card {
    background: linear-gradient(145deg, rgba(21,43,68,.98), rgba(13,29,48,.98));
    border: 1px solid rgba(117,166,218,.20);
    border-radius: 17px; padding: 17px 18px; min-height: 112px;
    box-shadow: 0 10px 28px rgba(0,0,0,.15);
}
.metric-label { color: #9fb8d5; font-size: .78rem; font-weight: 650; letter-spacing: .6px; }
.metric-value { color: #ffffff; font-size: 1.75rem; font-weight: 800; margin-top: 7px; }
.metric-note { color: #65c9ff; font-size: .75rem; margin-top: 2px; }
.panel {
    background: rgba(16,35,57,.88); border: 1px solid rgba(117,166,218,.18);
    border-radius: 18px; padding: 18px 20px; margin-bottom: 15px;
}
.small-muted { color: #9fb5ce; font-size: .83rem; }
div[data-testid="stDataFrame"] { border: 1px solid rgba(117,166,218,.2); border-radius: 12px; }
.stButton > button {
    border-radius: 11px; border: 1px solid #2c9ee8;
    background: linear-gradient(90deg,#087bc4,#16a6dc);
    color: white; font-weight: 700; min-height: 2.8rem;
}
.stButton > button:hover { border-color: #70d5ff; color: white; }
div[data-testid="stMetric"] {
    background: rgba(18,39,63,.75); border: 1px solid rgba(117,166,218,.2);
    padding: 12px 14px; border-radius: 14px;
}
h2, h3 { color: #f2f7ff !important; }
label, .stMarkdown, p { color: #d7e5f5; }
hr { border-color: rgba(117,166,218,.18); }
</style>
""", unsafe_allow_html=True)

# ------------------------- HELPERS -------------------------
@st.cache_data
def load_csv(path_string):
    return pd.read_csv(path_string)

@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)

def metric_card(label, value, note="SMART TRAFFIC"):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def section(text):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)

def pretty_class(value):
    return str(value).strip().title()

def safe_number(series):
    return pd.to_numeric(series, errors="coerce")

def chart_frame(data, x, y, color=None):
    frame = data[[x, y] + ([color] if color and color in data.columns else [])].copy()
    frame[y] = safe_number(frame[y])
    return frame.dropna(subset=[x, y])

# ------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown("## 🚦 SMART TRAFFIC")
    st.caption("AI-powered mobility intelligence")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["🏠 Overview", "📊 Traffic Analysis", "🤖 Model Performance", "🔮 AI Prediction", "🗂️ Dataset Explorer"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**PROJECT STATUS**")
    st.success("Dashboard interface active")
    st.caption("Machine Learning • Traffic Classification")
    st.markdown("---")
    st.caption("SMART TRAFFIC — University Project")

# ------------------------- CHECK FILES -------------------------
missing = [p.name for p in [DATA_FILE, REG_METRICS_FILE] if not p.exists()]
if missing:
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">SMART MOBILITY INTELLIGENCE</div>
      <h1>🚦 SMART TRAFFIC</h1>
      <p>AI dashboard for traffic monitoring and congestion prediction.</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("Les fichiers de résultats sont introuvables : " + ", ".join(missing))
    st.info("Ouvre le terminal dans le dossier SMART_TRAFFIC et exécute d'abord : python main.py")
    st.stop()

df = load_csv(str(DATA_FILE))
reg_metrics = load_csv(str(REG_METRICS_FILE))

if "Timestamp" in df.columns:
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
if "Traffic_Condition" in df.columns:
    df["Traffic_Condition"] = df["Traffic_Condition"].astype(str).str.strip().str.title()

summary = {}
if SUMMARY_FILE.exists():
    try:
        with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception:
        summary = {}

# ------------------------- HEADER -------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">SMART MOBILITY • ARTIFICIAL INTELLIGENCE</div>
  <h1>🚦 SMART TRAFFIC CONTROL CENTER</h1>
  <p>Real-time style analytics • Traffic intelligence • Machine learning prediction</p>
</div>
""", unsafe_allow_html=True)

# ------------------------- OVERVIEW -------------------------
if page == "🏠 Overview":
    section("📍 Executive overview")
    total = len(df)
    avg_speed = safe_number(df["Traffic_Speed_kmh"]).mean() if "Traffic_Speed_kmh" in df else float("nan")
    avg_vehicles = safe_number(df["Vehicle_Count"]).mean() if "Vehicle_Count" in df else float("nan")
    congestion = 0
    if "Traffic_Condition" in df and total:
        congestion = 100 * df["Traffic_Condition"].astype(str).str.lower().isin(["high", "élevé", "eleve"]).mean()
    accidents = 0
    if "Accident_Report" in df:
        accidents = int(safe_number(df["Accident_Report"]).fillna(0).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("TOTAL RECORDS", f"{total:,}", "Rows analyzed")
    with c2: metric_card("AVERAGE SPEED", f"{avg_speed:.1f} km/h" if pd.notna(avg_speed) else "N/A", "Traffic speed")
    with c3: metric_card("AVERAGE VEHICLES", f"{avg_vehicles:.1f}" if pd.notna(avg_vehicles) else "N/A", "Vehicles per record")
    with c4: metric_card("HIGH TRAFFIC SHARE", f"{congestion:.1f}%", "Records classified as High")

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        section("🚥 Traffic condition distribution")
        if "Traffic_Condition" in df:
            counts = df["Traffic_Condition"].value_counts().rename_axis("Traffic condition").reset_index(name="Records")
            st.bar_chart(counts.set_index("Traffic condition"), height=310)
        else:
            st.warning("Traffic_Condition column is unavailable.")
    with right:
        section("🌦️ Environmental overview")
        if "Weather_Condition" in df:
            weather = df["Weather_Condition"].fillna("Unknown").value_counts().rename_axis("Weather").reset_index(name="Records")
            st.bar_chart(weather.set_index("Weather"), height=310)
        else:
            st.info("Weather data unavailable.")

    section("📈 Traffic evolution")
    if "Timestamp" in df and "Vehicle_Count" in df:
        timeline = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").copy()
        if len(timeline) > 600:
            timeline = timeline.iloc[::max(1, len(timeline)//600)]
        timeline = timeline.set_index("Timestamp")
        st.line_chart(timeline[["Vehicle_Count"]], height=300)
    else:
        st.info("Timestamp or Vehicle_Count is unavailable.")

    st.markdown('<div class="panel"><b>Project objective</b><br><span class="small-muted">Analyze mobility data, understand congestion patterns, compare machine learning models, and predict traffic conditions from road and environmental indicators.</span></div>', unsafe_allow_html=True)

# ------------------------- TRAFFIC ANALYSIS -------------------------
elif page == "📊 Traffic Analysis":
    section("📊 Explore traffic patterns")
    filter_col1, filter_col2 = st.columns(2)
    filtered = df.copy()

    if "Traffic_Condition" in filtered:
        conditions = sorted(filtered["Traffic_Condition"].dropna().unique().tolist())
        selected_conditions = filter_col1.multiselect("Traffic condition", conditions, default=conditions)
        if selected_conditions:
            filtered = filtered[filtered["Traffic_Condition"].isin(selected_conditions)]

    if "Weather_Condition" in filtered:
        weathers = sorted(filtered["Weather_Condition"].dropna().astype(str).unique().tolist())
        selected_weather = filter_col2.multiselect("Weather condition", weathers, default=weathers)
        if selected_weather:
            filtered = filtered[filtered["Weather_Condition"].astype(str).isin(selected_weather)]

    a, b, c = st.columns(3)
    with a: metric_card("FILTERED RECORDS", f"{len(filtered):,}", "Current selection")
    with b:
        speed = safe_number(filtered["Traffic_Speed_kmh"]).mean() if "Traffic_Speed_kmh" in filtered else float("nan")
        metric_card("MEAN SPEED", f"{speed:.1f} km/h" if pd.notna(speed) else "N/A")
    with c:
        occ = safe_number(filtered["Road_Occupancy_%"]).mean() if "Road_Occupancy_%" in filtered else float("nan")
        metric_card("ROAD OCCUPANCY", f"{occ:.1f}%" if pd.notna(occ) else "N/A")

    left, right = st.columns(2)
    with left:
        section("🚗 Vehicles by traffic condition")
        if "Traffic_Condition" in filtered and "Vehicle_Count" in filtered:
            t = filtered.groupby("Traffic_Condition")["Vehicle_Count"].mean().sort_values(ascending=False)
            st.bar_chart(t, height=300)
    with right:
        section("⚡ Average speed by condition")
        if "Traffic_Condition" in filtered and "Traffic_Speed_kmh" in filtered:
            t = filtered.groupby("Traffic_Condition")["Traffic_Speed_kmh"].mean().sort_values()
            st.bar_chart(t, height=300)

    section("🕒 Hourly traffic profile")
    if "Hour" not in filtered and "Timestamp" in filtered:
        filtered["Hour"] = pd.to_datetime(filtered["Timestamp"], errors="coerce").dt.hour
    if "Hour" in filtered and "Vehicle_Count" in filtered:
        hourly = filtered.groupby("Hour")["Vehicle_Count"].mean().sort_index()
        st.line_chart(hourly, height=300)

    left, right = st.columns(2)
    with left:
        section("🚦 Traffic light state")
        if "Traffic_Light_State" in filtered:
            counts = filtered["Traffic_Light_State"].fillna("Unknown").value_counts()
            st.bar_chart(counts, height=260)
    with right:
        section("🅿️ Parking availability")
        if "Parking_Availability" in filtered and "Traffic_Condition" in filtered:
            parking = filtered.groupby("Traffic_Condition")["Parking_Availability"].mean()
            st.bar_chart(parking, height=260)

# ------------------------- MODEL PERFORMANCE -------------------------
elif page == "🤖 Model Performance":
    section("🤖 Machine learning performance")
    st.markdown('<div class="panel"><b>Evaluation strategy</b><br><span class="small-muted">The project uses a chronological train/test split to respect the time order of traffic observations.</span></div>', unsafe_allow_html=True)

    st.subheader("Regression models")
    st.caption("Metrics: MAE, MSE, RMSE and R²")
    st.dataframe(reg_metrics, use_container_width=True, hide_index=True)

    numeric_cols = [c for c in ["MAE", "MSE", "RMSE", "R2", "R²"] if c in reg_metrics.columns]
    model_col = next((c for c in ["Model", "model", "Model_Name"] if c in reg_metrics.columns), None)
    if model_col and numeric_cols:
        chosen_metric = st.selectbox("Compare models using", numeric_cols, index=numeric_cols.index("RMSE") if "RMSE" in numeric_cols else 0)
        plot_data = reg_metrics[[model_col, chosen_metric]].copy().set_index(model_col)
        st.bar_chart(plot_data, height=300)

    st.markdown("---")
    st.subheader("Traffic classification")
    if CLASS_REPORT_FILE.exists():
        report = load_csv(str(CLASS_REPORT_FILE))
        st.dataframe(report, use_container_width=True, hide_index=True)
    else:
        st.info("Classification report file not found. Verify that main.py saved classification_report.csv.")

    if CONFUSION_FILE.exists():
        st.subheader("Confusion matrix")
        matrix = load_csv(str(CONFUSION_FILE),)
        if matrix.shape[1] > 1:
            first_col = matrix.columns[0]
            matrix = matrix.set_index(first_col)
        st.dataframe(matrix, use_container_width=True)
        st.caption("Rows and columns represent the actual and predicted traffic classes, according to the export order in main.py.")

# ------------------------- AI PREDICTION -------------------------
elif page == "🔮 AI Prediction":
    section("🔮 Predict traffic condition")
    st.markdown('<div class="panel"><b>AI prediction module</b><br><span class="small-muted">Enter road, time and environmental information. The trained Random Forest classifier estimates the traffic condition.</span></div>', unsafe_allow_html=True)

    if not CLASS_MODEL_FILE.exists():
        st.error("Le modèle classification_model.joblib est introuvable.")
        st.info("Exécute d'abord python main.py pour entraîner et sauvegarder le modèle.")
    else:
        try:
            model = load_model(str(CLASS_MODEL_FILE))
            with st.form("prediction_form"):
                st.subheader("1. Time and location")
                x1, x2, x3, x4 = st.columns(4)
                with x1: hour = st.slider("Hour", 0, 23, 8)
                with x2: day = st.slider("Day", 1, 31, 15)
                with x3: month = st.selectbox("Month", list(range(1, 13)), index=5)
                with x4: day_of_week = st.selectbox("Day of week", list(range(7)), index=0)

                x1, x2 = st.columns(2)
                with x1: latitude = st.number_input("Latitude", value=33.5731, format="%.6f")
                with x2: longitude = st.number_input("Longitude", value=-7.5898, format="%.6f")

                st.subheader("2. Road and environment")
                x1, x2, x3 = st.columns(3)
                with x1: accident = st.selectbox("Accident report", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                with x2: ride_demand = st.number_input("Ride-sharing demand", min_value=0.0, value=30.0)
                with x3: parking = st.number_input("Parking availability", min_value=0.0, value=50.0)

                x1, x2 = st.columns(2)
                with x1: light = st.selectbox("Traffic light state", ["Green", "Yellow", "Red"])
                with x2: weather = st.selectbox("Weather condition", ["Clear", "Cloudy", "Rainy", "Foggy", "Sunny", "Stormy"])

                submitted = st.form_submit_button("🚀 PREDICT TRAFFIC CONDITION", use_container_width=True)

            if submitted:
                input_df = pd.DataFrame([{
                    "Hour": hour,
                    "Day": day,
                    "Month": month,
                    "DayOfWeek": day_of_week,
                    "Latitude": latitude,
                    "Longitude": longitude,
                    "Accident_Report": accident,
                    "Ride_Sharing_Demand": ride_demand,
                    "Parking_Availability": parking,
                    "Traffic_Light_State": light,
                    "Weather_Condition": weather,
                }])
                prediction = model.predict(input_df)[0]
                prediction_text = pretty_class(prediction)
                st.markdown("---")
                st.subheader("Prediction result")
                if prediction_text.lower() == "high":
                    st.error(f"🚨 {prediction_text} traffic — congestion risk is high.")
                elif prediction_text.lower() == "medium":
                    st.warning(f"⚠️ {prediction_text} traffic — moderate congestion.")
                else:
                    st.success(f"✅ {prediction_text} traffic — traffic flow is relatively smooth.")

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_df)[0]
                    classes = getattr(model, "classes_", None)
                    if classes is None and hasattr(model, "named_steps"):
                        last_step = list(model.named_steps.values())[-1]
                        classes = getattr(last_step, "classes_", None)
                    if classes is not None:
                        probability_df = pd.DataFrame({"Class": classes, "Probability (%)": probabilities * 100}).set_index("Class")
                        st.caption("Model confidence by class")
                        st.bar_chart(probability_df, height=220)
        except Exception as e:
            st.error("La prédiction n'a pas pu être effectuée avec les variables actuelles du modèle.")
            st.code(str(e))
            st.info("Vérifie que les noms et l'ordre des variables dans main.py correspondent au formulaire du Dashboard.")

# ------------------------- DATASET EXPLORER -------------------------
elif page == "🗂️ Dataset Explorer":
    section("🗂️ Dataset explorer")
    st.write(f"**{len(df):,}** rows  •  **{len(df.columns)}** columns")
    search = st.text_input("Search in column names", placeholder="Example: Speed, Weather, Traffic...")
    visible_cols = [c for c in df.columns if search.lower() in c.lower()] if search else list(df.columns)
    if visible_cols:
        st.dataframe(df[visible_cols], use_container_width=True, height=470)
    else:
        st.warning("No column matches your search.")
    left, right = st.columns(2)
    with left:
        st.subheader("Data types")
        types = df.dtypes.astype(str).rename("Data type").to_frame()
        st.dataframe(types, use_container_width=True)
    with right:
        st.subheader("Missing values")
        missing_values = df.isna().sum().rename("Missing values").to_frame()
        st.dataframe(missing_values, use_container_width=True)

# ------------------------- FOOTER -------------------------
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#7892ae;font-size:.78rem;padding:8px">'
    'SMART TRAFFIC • AI-POWERED CONGESTION ANALYSIS • UNIVERSITY PROJECT</div>',
    unsafe_allow_html=True,
)
