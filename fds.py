import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import re

# =========================================================
# F1 RACE INTELLIGENCE
# Put exported CSV files inside ./data/
# =========================================================

st.set_page_config(
    page_title="F1 Race Intelligence",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = Path("data")

# ---------- F1-inspired styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0b0d12; color: #f4f4f5; }
[data-testid="stSidebar"] { background: #11141b; border-right: 1px solid #272b35; }
h1, h2, h3 { font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: .4px; }
h1 { font-size: 3rem !important; font-weight: 800 !important; }
h2 { font-size: 2rem !important; }
h3 { font-size: 1.4rem !important; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #171b24, #11141b);
    border: 1px solid #292e39; padding: 15px; border-radius: 12px;
}
[data-testid="stMetricLabel"] { color: #aeb4c0 !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; }
.f1-red { color: #e10600; font-weight: 800; }
.hero {
    background: linear-gradient(110deg, #171b24 0%, #11141b 60%, #2a1012 100%);
    border: 1px solid #303541; border-left: 6px solid #e10600;
    padding: 24px 28px; border-radius: 14px; margin-bottom: 18px;
}
.hero-kicker { color: #e10600; font-size:  .82rem; font-weight: 800; letter-spacing: 2px; }
.hero-title { font-family: 'Barlow Condensed', sans-serif; font-size: 2.5rem; font-weight: 800; line-height: 1.05; }
.hero-sub { color: #aeb4c0; margin-top: 7px; }
.driver-row {
    display:flex; align-items:center; gap:14px; background:#151922;
    border:1px solid #292e39; border-radius:10px; padding:12px 15px; margin:7px 0;
}
.position {
    min-width:35px; height:35px; display:flex; align-items:center; justify-content:center;
    background:#e10600; color:white; font-weight:800; border-radius:7px;
}
.driver-name { font-weight:700; color:#f5f5f5; flex:1; }
.driver-meta { color:#aeb4c0; font-size:.83rem; }
.podium-card {
    background:linear-gradient(145deg,#1b202a,#12151c);
    border:1px solid #303541; border-radius:12px; padding:16px; text-align:center;
}
.podium-pos { color:#e10600; font-weight:800; letter-spacing:1.5px; font-size:.8rem; }
.podium-driver { font-family:'Barlow Condensed'; font-size:1.55rem; font-weight:800; margin-top:5px; }
.podium-score { color:#aeb4c0; font-size:.8rem; margin-top:3px; }
hr { border-color:#292e39 !important; }
</style>
""", unsafe_allow_html=True)

# ---------- Helpers ----------
def read_csv(filename, required=False):
    path = DATA_DIR / filename
    if not path.exists():
        if required:
            st.error(f"Missing file: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {path}: {exc}")
        return pd.DataFrame()

def first_existing(*filenames):
    for filename in filenames:
        path = DATA_DIR / filename
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()

def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()

def find_col(df, candidates):
    lower_map = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None

def metric_card(label, value, delta=None):
    st.metric(label, value, delta)

def show_driver_rows(df, name_col, rank_col, detail_col=None):
    if df.empty:
        st.info("No driver prediction rows are available for this selection.")
        return
    for _, row in df.iterrows():
        rank = int(row[rank_col]) if pd.notna(row[rank_col]) else "-"
        name = normalize_text(row[name_col])
        detail = ""
        if detail_col and detail_col in df.columns and pd.notna(row[detail_col]):
            detail = str(row[detail_col])
        st.markdown(
            f'<div class="driver-row"><div class="position">{rank}</div>'
            f'<div class="driver-name">{name}</div>'
            f'<div class="driver-meta">{detail}</div></div>',
            unsafe_allow_html=True
        )

def apply_dark_plot(fig, height=420):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="#0b0d12", plot_bgcolor="#11141b",
        font=dict(color="#e8eaf0", family="Inter"),
        margin=dict(l=15, r=15, t=35, b=15),
        xaxis=dict(gridcolor="#292e39"),
        yaxis=dict(gridcolor="#292e39")
    )
    return fig

# ---------- Load exported prediction files ----------
predictions = first_existing(
    "F1_PreQualifying_Main_Model_R16_R23.csv",
    "F1_PreQualifying_Main_Model.csv",
    "prequalifying_predictions.csv"
)
championship = first_existing(
    "F1_Championship_Forecast.csv",
    "championship_forecast.csv"
)
evaluation = first_existing(
    "F1_Model_Evaluation.csv",
    "model_evaluation.csv"
)
race_comparison = first_existing(
    "F1_Race_Wise_Comparison.csv",
    "race_wise_comparison.csv"
)
driver_comparison = first_existing(
    "F1_Driver_Prediction_Comparison.csv",
    "driver_prediction_comparison.csv"
)

# ---------- Historical F1 dataset files ----------
results = read_csv("results.csv")
races = read_csv("races.csv")
drivers = read_csv("drivers.csv")
constructors = read_csv("constructors.csv")
driver_standings = read_csv("driver_standings.csv")

# Join historical race results to readable names
history = pd.DataFrame()
if not results.empty and not races.empty and not drivers.empty:
    history = results.merge(
        races[["raceId", "year", "round", "name"]],
        on="raceId", how="left"
    )
    history = history.merge(
        drivers[["driverId", "forename", "surname"]],
        on="driverId", how="left"
    )
    history["driver_name"] = (
        history["forename"].fillna("") + " " +
        history["surname"].fillna("")
    ).str.strip()
    if not constructors.empty and "constructorId" in history.columns:
        history = history.merge(
            constructors[["constructorId", "name"]].rename(
                columns={"name": "team_name"}
            ),
            on="constructorId", how="left"
        )

# ---------- Sidebar navigation ----------
st.sidebar.markdown('<div class="f1-red">F1 RACE INTELLIGENCE</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "NAVIGATION",
    ["Race Winner Prediction", "Championship Forecast", "Actual vs Predicted"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Pre-Qualifying Random Forest Model")

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">FORMULA 1 • DATA-DRIVEN RACE ANALYSIS</div>
  <div class="hero-title">F1 RACE INTELLIGENCE</div>
  <div class="hero-sub">Race predictions, championship outlook and performance comparison</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# PAGE 1: RACE WINNER PREDICTION
# =========================================================
if page == "Race Winner Prediction":
    st.header("Race Winner Prediction")
    if predictions.empty:
        st.error("Prediction CSV not found. Add F1_PreQualifying_Main_Model_R16_R23.csv to the data folder.")
        st.stop()

    round_col = find_col(predictions, ["round"])
    gp_col = find_col(predictions, ["name", "race_name", "grand_prix"])
    driver_col = find_col(predictions, ["driver_name", "driver", "full_name"])
    rank_col = find_col(predictions, ["predicted_rank", "predicted_position_rank", "rank"])
    score_col = find_col(predictions, ["predicted_position", "prediction", "predicted_score"])

    if not all([round_col, driver_col, rank_col]):
        st.error("Prediction CSV must contain round, driver_name and predicted_rank columns.")
        st.write("Detected columns:", list(predictions.columns))
        st.stop()

    predictions[rank_col] = pd.to_numeric(predictions[rank_col], errors="coerce")
    predictions[round_col] = pd.to_numeric(predictions[round_col], errors="coerce")
    rounds = sorted(predictions[round_col].dropna().unique())
    round_labels = {}
    for rnd in rounds:
        subset = predictions[predictions[round_col] == rnd]
        gp = normalize_text(subset[gp_col].iloc[0]) if gp_col else f"Round {int(rnd)}"
        round_labels[int(rnd)] = f"Round {int(rnd)}  |  {gp}"

    selected_round = st.selectbox(
        "SELECT GRAND PRIX",
        rounds,
        format_func=lambda x: round_labels.get(int(x), f"Round {int(x)}")
    )
    race_pred = predictions[predictions[round_col] == selected_round].copy()
    race_pred = race_pred.sort_values(rank_col)
    gp_name = normalize_text(race_pred[gp_col].iloc[0]) if gp_col else f"Round {int(selected_round)}"

    st.markdown(f"### ROUND {int(selected_round)}  /  {gp_name.upper()}")
    st.caption("Pre-Qualifying model output • Predicted positions are estimates from the model.")

    # Current points as of the previous completed round, where available
    current_points = pd.DataFrame()
    if not driver_standings.empty and not history.empty:
        prior = history[
            (history["year"] == 2026) &
            (history["round"] < selected_round)
        ]
        if not prior.empty:
            last_race_id = prior.sort_values("round")["raceId"].max()
            current_points = driver_standings[
                driver_standings["raceId"] == last_race_id
            ].merge(
                drivers[["driverId", "forename", "surname"]],
                on="driverId", how="left"
            )
            current_points["driver_name"] = (
                current_points["forename"].fillna("") + " " +
                current_points["surname"].fillna("")
            ).str.strip()

    # Podium
    st.subheader("Predicted Podium")
    podium = race_pred.head(3).reset_index(drop=True)
    podium_cols = st.columns(3)
    for i, col in enumerate(podium_cols):
        with col:
            if i < len(podium):
                driver = normalize_text(podium.iloc[i][driver_col])
                score = podium.iloc[i][score_col] if score_col else None
                st.markdown(
                    f'<div class="podium-card"><div class="podium-pos">P{i+1}</div>'
                    f'<div class="podium-driver">{driver}</div>'
                    f'<div class="podium-score">Predicted position: {float(score):.2f}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    st.markdown("---")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Predicted Top 10")
        top10 = race_pred.head(10).copy().reset_index(drop=True)
        # Attach current points when historical standings are available
        if not current_points.empty:
            top10 = top10.merge(
                current_points[["driver_name", "points", "position"]].rename(
                    columns={"points": "current_points", "position": "championship_position"}
                ),
                left_on=driver_col, right_on="driver_name", how="left"
            )
        for _, row in top10.iterrows():
            rank = int(row[rank_col])
            name = normalize_text(row[driver_col])
            points_text = ""
            if "current_points" in top10.columns and pd.notna(row.get("current_points")):
                points_text = f"Current points: {row['current_points']:.0f}"
            st.markdown(
                f'<div class="driver-row"><div class="position">{rank}</div>'
                f'<div class="driver-name">{name}</div>'
                f'<div class="driver-meta">{points_text}</div></div>',
                unsafe_allow_html=True
            )
    with right:
        st.subheader("Race Snapshot")
        metric_card("Drivers predicted", f"{len(race_pred)}")
        metric_card("Predicted winner", normalize_text(race_pred.iloc[0][driver_col]))
        if score_col:
            metric_card("Winner predicted position", f"{float(race_pred.iloc[0][score_col]):.2f}")
        if not current_points.empty:
            metric_card("Standings updated through", f"Round {int(selected_round)-1}")

    st.markdown("---")
    st.subheader("Driver's Previous Race Results")
    if history.empty:
        st.info("To show Round 1 to previous-round history, add results.csv, races.csv and drivers.csv to the data folder.")
    else:
        driver_options = sorted(race_pred[driver_col].dropna().astype(str).unique())
        selected_driver = st.selectbox("SELECT DRIVER", driver_options)
        driver_history = history[
            (history["year"] == 2026) &
            (history["driver_name"].str.casefold() == selected_driver.casefold()) &
            (history["round"] < selected_round)
        ].sort_values("round")

        if driver_history.empty:
            st.info("No earlier 2026 race results found for this driver in the historical dataset.")
        else:
            hist_cols = ["round", "name", "position", "points"]
            hist_cols = [c for c in hist_cols if c in driver_history.columns]
            display_history = driver_history[hist_cols].copy()
            display_history = display_history.rename(columns={
                "round": "Round", "name": "Grand Prix",
                "position": "Actual Finish", "points": "Points"
            })
            st.dataframe(display_history, use_container_width=True, hide_index=True)

            # Driver performance trend: race-by-race finishing position
            trend_data = driver_history.copy()
            trend_data["position_numeric"] = pd.to_numeric(
                trend_data["position"], errors="coerce"
            )
            trend_data = trend_data.dropna(subset=["position_numeric"]).sort_values("round")

            if not trend_data.empty:
                st.markdown("---")
                st.subheader(f"{selected_driver} • Performance Trend")
                st.caption("Race-by-race finishing position in the selected season. Lower position number means a better finish.")

                trend_fig = go.Figure()
                trend_fig.add_trace(go.Scatter(
                    x=trend_data["round"],
                    y=trend_data["position_numeric"],
                    mode="lines+markers+text",
                    text=trend_data["position_numeric"].astype(int).astype(str),
                    textposition="top center",
                    line=dict(color="#e10600", width=3),
                    marker=dict(size=10, color="#e10600", line=dict(color="#ffffff", width=1)),
                    name="Finishing Position",
                    hovertemplate="Round %{x}<br>Finishing position: P%{y}<extra></extra>"
                ))
                trend_fig.update_layout(
                    xaxis_title="Race Round",
                    yaxis_title="Finishing Position",
                    yaxis=dict(autorange="reversed", dtick=1),
                    xaxis=dict(
                        tickmode="array",
                        tickvals=trend_data["round"].tolist(),
                        ticktext=[f"R{int(r)}" for r in trend_data["round"]]
                    )
                )
                st.plotly_chart(
                    apply_dark_plot(trend_fig, 390),
                    use_container_width=True
                )
            else:
                st.info("No classified finishing positions are available to plot for this driver.")

# =========================================================
# PAGE 2: CHAMPIONSHIP FORECAST
# =========================================================
elif page == "Championship Forecast":
    st.header("Drivers' Championship Forecast")
    if championship.empty:
        st.error("Championship forecast CSV not found. Add F1_Championship_Forecast.csv to the data folder.")
        st.stop()

    st.caption("Projected championship standings from the exported forecast.")
    st.write("Detected forecast columns:", ", ".join(map(str, championship.columns)))

    name_col = find_col(championship, ["driver_name", "driver", "full_name", "name"])
    rank_col = find_col(championship, ["projected_position", "predicted_position", "position", "rank", "projected_rank"])
    points_col = find_col(championship, ["projected_points", "predicted_points", "forecast_points", "total_points", "points"])

    if name_col is None:
        st.error("Could not identify the driver-name column in the championship CSV.")
        st.stop()

    view = championship.copy()
    if rank_col:
        view[rank_col] = pd.to_numeric(view[rank_col], errors="coerce")
        view = view.sort_values(rank_col)
    if points_col:
        view[points_col] = pd.to_numeric(view[points_col], errors="coerce")
        st.subheader("Projected Points")
        chart_df = view.head(10).sort_values(points_col, ascending=True)
        fig = px.bar(
            chart_df, x=points_col, y=name_col, orientation="h",
            text=points_col, color_discrete_sequence=["#e10600"]
        )
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
        st.plotly_chart(apply_dark_plot(fig, 500), use_container_width=True)

    st.subheader("Projected Standings")
    st.dataframe(view, use_container_width=True, hide_index=True)

# =========================================================
# PAGE 3: ACTUAL VS PREDICTED
# =========================================================
elif page == "Actual vs Predicted":
    st.header("Actual vs Predicted")
    st.caption("Race-wise comparison of the model's predicted Top 10 against actual race results.")

    # Prefer driver-level comparison file; it contains per-driver predicted and actual positions.
    comp = driver_comparison.copy()
    if comp.empty and not race_comparison.empty:
        comp = race_comparison.copy()

    if comp.empty:
        st.error("Comparison CSV not found. Add F1_Driver_Prediction_Comparison.csv to the data folder.")
        st.stop()

    round_col = find_col(comp, ["round"])
    gp_col = find_col(comp, ["name", "race_name", "grand_prix"])
    driver_col = find_col(comp, ["driver_name", "driver", "full_name"])
    pred_rank_col = find_col(comp, ["predicted_rank", "predicted_position_rank", "predicted_position"])
    actual_col = find_col(comp, ["actual_position", "actual_rank", "position"])

    if not all([round_col, driver_col, actual_col]):
        st.error("Comparison file needs round, driver_name and actual_position columns.")
        st.write("Detected columns:", list(comp.columns))
        st.stop()

    comp[round_col] = pd.to_numeric(comp[round_col], errors="coerce")
    comp[actual_col] = pd.to_numeric(comp[actual_col], errors="coerce")
    if pred_rank_col:
        comp[pred_rank_col] = pd.to_numeric(comp[pred_rank_col], errors="coerce")

    rounds = sorted(comp[round_col].dropna().unique())
    labels = {}
    for rnd in rounds:
        sub = comp[comp[round_col] == rnd]
        gp = normalize_text(sub[gp_col].iloc[0]) if gp_col else f"Round {int(rnd)}"
        labels[int(rnd)] = f"Round {int(rnd)}  |  {gp}"

    selected_round = st.selectbox(
        "SELECT GRAND PRIX",
        rounds,
        format_func=lambda x: labels.get(int(x), f"Round {int(x)}"),
        key="comparison_round"
    )
    selected = comp[comp[round_col] == selected_round].copy()

    if pred_rank_col and pred_rank_col.lower() != "predicted_position":
        selected["predicted_rank_display"] = selected[pred_rank_col]
    elif "predicted_rank" in selected.columns:
        selected["predicted_rank_display"] = selected["predicted_rank"]
    else:
        selected["predicted_rank_display"] = np.nan

    # If predicted_position is a raw regression estimate and predicted_rank is missing,
    # derive ranking within the selected GP from the raw prediction estimate.
    if selected["predicted_rank_display"].isna().all():
        raw_pred_col = find_col(selected, ["predicted_position", "prediction"])
        if raw_pred_col:
            selected["predicted_rank_display"] = selected[raw_pred_col].rank(method="first")

    selected = selected.dropna(subset=[actual_col])
    selected = selected[
        (selected[actual_col] <= 10) |
        (selected["predicted_rank_display"] <= 10)
    ].copy()
    selected = selected.sort_values("predicted_rank_display")

    st.markdown(f"### ROUND {int(selected_round)}")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Predicted Top 10")
        predicted_top = selected.dropna(subset=["predicted_rank_display"]).nsmallest(
            10, "predicted_rank_display"
        )
        show_driver_rows(predicted_top, driver_col, "predicted_rank_display")
    with b:
        st.markdown("#### Actual Top 10")
        actual_top = selected.nsmallest(10, actual_col).copy()
        actual_top["actual_rank_display"] = actual_top[actual_col]
        show_driver_rows(actual_top, driver_col, "actual_rank_display")

    if not predicted_top.empty and not actual_top.empty:
        predicted_names = set(predicted_top[driver_col].astype(str))
        actual_names = set(actual_top[driver_col].astype(str))
        correct = len(predicted_names.intersection(actual_names))
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Correct Top-10 drivers", f"{correct}/10")
        m2.metric("Top-10 overlap", f"{correct * 10:.0f}%")
        predicted_winner = predicted_top.sort_values("predicted_rank_display").iloc[0][driver_col]
        actual_winner = actual_top.sort_values(actual_col).iloc[0][driver_col]
        m3.metric("Winner prediction", "Correct" if predicted_winner == actual_winner else "Incorrect")

        # Combined Top-10 comparison table
        merged = selected[[driver_col, "predicted_rank_display", actual_col]].copy()
        merged = merged.rename(columns={
            driver_col: "Driver",
            "predicted_rank_display": "Predicted Position",
            actual_col: "Actual Position"
        })
        merged = merged.sort_values("Predicted Position")
        st.subheader("Top-10 Comparison")
        st.dataframe(merged.head(10), use_container_width=True, hide_index=True)

# ---------- Footer ----------
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#737b89;font-size:.78rem;">'
    'F1 RACE INTELLIGENCE • PRE-QUALIFYING RANDOM FOREST'
    '</div>',
    unsafe_allow_html=True
)
