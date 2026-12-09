from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# F1 RACE INTELLIGENCE | Post-Qualifying Random Forest
# Put the notebook's exported CSV files in ./data/
# ------------------------------------------------------------
st.set_page_config(
    page_title="F1 Race Intelligence | 2026",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

COLORS = {
    "bg": "#08090c", "panel": "#111216", "panel2": "#17181d",
    "line": "#292a30", "muted": "#9b9ca4", "text": "#f4f4f5",
    "red": "#e10600", "gold": "#d6b34a", "green": "#23c99a",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');
:root {{ color-scheme: dark; }}
html, body, [class*="css"] {{ font-family: Inter, sans-serif; }}
.stApp {{ background: {COLORS['bg']}; color: {COLORS['text']}; }}
[data-testid="stSidebar"] {{ background: #101115; border-right: 1px solid {COLORS['line']}; }}
h1,h2,h3 {{ font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: .25px; }}
h1 {{ font-size: 2.65rem !important; font-weight: 800 !important; }}
h2 {{ font-size: 2rem !important; }}
h3 {{ font-size: 1.45rem !important; }}
[data-testid="stMetric"] {{ background: linear-gradient(145deg,#17181d,#101115); border:1px solid {COLORS['line']}; padding:14px 16px; border-radius:13px; }}
[data-testid="stMetricLabel"] {{ color: {COLORS['muted']} !important; }}
[data-testid="stMetricValue"] {{ color: #fff !important; }}
.hero {{ padding: 25px 30px; border:1px solid #292a30; border-left:5px solid {COLORS['red']}; border-radius:16px; background:linear-gradient(110deg,#17181d 0%,#101115 72%,#211112 100%); margin-bottom:22px; }}
.kicker {{ color:{COLORS['gold']}; font-size:.76rem; font-weight:800; letter-spacing:2px; }}
.hero-title {{ font-family:'Barlow Condensed'; font-size:2.7rem; font-weight:800; line-height:1.05; margin-top:5px; }}
.hero-sub {{ color:#a6a7ae; margin-top:7px; max-width:850px; }}
.podium {{ background:linear-gradient(145deg,#1b1c22,#111216); border:1px solid #303139; border-radius:15px; padding:20px 18px; min-height:180px; }}
.podium.p1 {{ border-top:3px solid #d6b34a; }} .podium.p2 {{ border-top:3px solid #9ca3af; }} .podium.p3 {{ border-top:3px solid #b77950; }}
.podium-label {{ color:{COLORS['gold']}; font-size:.75rem; font-weight:800; letter-spacing:1.5px; }}
.podium-name {{ font-family:'Barlow Condensed'; font-size:1.75rem; font-weight:800; margin:8px 0 3px; }}
.podium-team {{ color:#a6a7ae; font-size:.83rem; }} .podium-stat {{ margin-top:15px; font-size:.9rem; color:#d9d9dd; }}
.driver-line {{ display:grid; grid-template-columns:42px minmax(130px,1.5fr) minmax(100px,1fr) 95px 110px; gap:12px; align-items:center; background:#111216; border:1px solid #25262c; border-radius:10px; padding:11px 13px; margin:6px 0; }}
.pos {{ color:{COLORS['gold']}; font-family:'Barlow Condensed'; font-size:1.25rem; font-weight:800; }}
.dname {{ font-weight:700; }} .subtle {{ color:#96979f; font-size:.8rem; }}
.prob-track {{ height:7px; background:#2a2b31; border-radius:99px; overflow:hidden; margin-top:5px; }}
.prob-fill {{ height:100%; background:{COLORS['gold']}; border-radius:99px; }}
.section-note {{ color:#a1a2aa; font-size:.88rem; }}
.smallcaps {{ color:{COLORS['gold']}; font-size:.75rem; letter-spacing:1.5px; font-weight:800; }}
hr {{ border-color:#282930 !important; }}
[data-testid="stDataFrame"] {{ border:1px solid #292a30; border-radius:10px; }}
</style>
""", unsafe_allow_html=True)

# ---------- Data helpers ----------
def load_csv(*names):
    for name in names:
        path = DATA_DIR / name
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception as exc:
                st.warning(f"Could not read {name}: {exc}")
    return pd.DataFrame()


def col(df, *names):
    if df.empty:
        return None
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def clean_name(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", " ", value).strip().lower()
    if value == "kimi antonelli":
        value = "andrea kimi antonelli"
    return value


def fmt_num(value, digits=1):
    try:
        if pd.isna(value):
            return "—"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def dark_fig(fig, height=400):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"], family="Inter"),
        margin=dict(l=12, r=15, t=35, b=12),
        xaxis=dict(gridcolor="#2a2b31"), yaxis=dict(gridcolor="#2a2b31"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig



def show_table(df, height=None):
    if df.empty:
        st.info("No data is available for this view yet.")
    else:
        if height is None:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                height=height
            )



def softmax_win_likelihood(predicted_positions):
    """Relative model-derived likelihood, not a calibrated probability."""
    values = pd.to_numeric(predicted_positions, errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, np.nanmax(values[np.isfinite(values)]) + 5 if np.isfinite(values).any() else 25)
    logits = -values / 2.5
    logits -= np.max(logits)
    weights = np.exp(logits)
    return weights / weights.sum() * 100 if weights.sum() else np.zeros(len(values))


def get_team_map(drivers_df, constructors_df):
    if drivers_df.empty or constructors_df.empty:
        return {}
    did, cid = col(drivers_df, "driverId"), col(drivers_df, "constructorId")
    c_id, c_name = col(constructors_df, "constructorId"), col(constructors_df, "name")
    if not all([did, cid, c_id, c_name]):
        return {}
    mapping = drivers_df[[did, cid]].merge(constructors_df[[c_id, c_name]], left_on=cid, right_on=c_id, how="left")
    return dict(zip(mapping[did], mapping[c_name]))


# ---------- Load files ----------
predictions = load_csv("F1_PostQualifying_Main_Model_R16_R23.csv")
championship = load_csv("F1_Championship_Forecast.csv")
evaluation = load_csv("F1_Model_Evaluation.csv")
race_comparison = load_csv("F1_Race_Wise_Comparison.csv")
driver_comparison = load_csv("F1_Driver_Prediction_Comparison.csv")
winner_comparison = load_csv("F1_PostQualifying_Winner_Comparison_R16_R23.csv")
top10_comparison = load_csv("F1_PostQualifying_Top10_Comparison_R16_R23.csv")
actual_future = load_csv("F1_2026_R16_R23_Actual_Results.csv", "F1_2026_R16_R23_Actual_Results(1).csv")
results = load_csv("results.csv")
races = load_csv("races.csv")
drivers = load_csv("drivers.csv")
constructors = load_csv("constructors.csv")
standings = load_csv("driver_standings.csv")

# Normalize prediction fields
if not predictions.empty:
    for c in ["round", "driverId", "qualifying_position", "grid", "predicted_position", "predicted_rank"]:
        if c in predictions.columns:
            predictions[c] = pd.to_numeric(predictions[c], errors="coerce")

# Build historical 2026 race result table (Rounds 1-15) from the season data
history = pd.DataFrame()
if not results.empty and not races.empty and not drivers.empty:
    r_race, r_driver = col(results, "raceId"), col(results, "driverId")
    c_race, c_year, c_round, c_gp = col(races, "raceId"), col(races, "year"), col(races, "round"), col(races, "name")
    d_id, d_first, d_last = col(drivers, "driverId"), col(drivers, "forename"), col(drivers, "surname")
    if all([r_race, r_driver, c_race, c_year, c_round, c_gp, d_id, d_first, d_last]):
        hist = results.merge(races[[c_race, c_year, c_round, c_gp]], left_on=r_race, right_on=c_race, how="inner")
        hist = hist[hist[c_year] == 2026].copy()
        hist = hist.merge(drivers[[d_id, d_first, d_last]], left_on=r_driver, right_on=d_id, how="left")
        hist["driver_name"] = (hist[d_first].fillna("") + " " + hist[d_last].fillna("")).str.strip()
        hist["round"] = pd.to_numeric(hist[c_round], errors="coerce")
        hist["race_name"] = hist[c_gp].astype(str)
        hist["actual_position"] = pd.to_numeric(hist[col(hist, "position")], errors="coerce") if col(hist, "position") else np.nan
        hist["points"] = pd.to_numeric(hist[col(hist, "points")], errors="coerce") if col(hist, "points") else 0
        hist["driver_key"] = hist["driver_name"].map(clean_name)
        history = hist[hist["round"].between(1, 15)].copy()
        # Team is taken from each race result's constructorId, not inferred from the driver table.
        result_constructor = col(history, "constructorId")
        constructor_id = col(constructors, "constructorId")
        constructor_name = col(constructors, "name")
        if result_constructor and constructor_id and constructor_name:
            history = history.merge(
                constructors[[constructor_id, constructor_name]].rename(
                    columns={constructor_id: "_constructor_id", constructor_name: "team"}
                ),
                left_on=result_constructor,
                right_on="_constructor_id",
                how="left",
            )

# ---------- Sidebar / Header ----------
st.sidebar.markdown("<div class='smallcaps'>F1 RACE INTELLIGENCE</div>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "NAVIGATION",
    ["Race Prediction Board", "Championship Forecast", "Model Evaluation", "Predicted vs Actual", "Driver Performance Trend"],
)
st.sidebar.divider()
st.sidebar.caption("2026 Season · Post-Qualifying Random Forest")
st.sidebar.caption("Historical results: R1–R15 · Predictions: R16–R23")

st.markdown("""
<div class="hero">
  <div class="kicker">FORMULA 1 · 2026 SEASON</div>
  <div class="hero-title">F1 RACE INTELLIGENCE</div>
  <div class="hero-sub">Race projections, championship outlook and model performance, powered by the Post-Qualifying Random Forest model.</div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 1. RACE PREDICTION BOARD
# ============================================================
if page == "Race Prediction Board":
    st.header("Projection Boards")
    st.markdown("<div class='section-note'>Choose any 2026 Grand Prix. Rounds 1–15 show actual results; Rounds 16–23 show model predictions.</div>", unsafe_allow_html=True)

    gp_by_round = {}
    if not history.empty:
        gp_by_round.update({int(r): n for r, n in history.groupby("round")["race_name"].first().items()})
    if not predictions.empty and "round" in predictions.columns:
        p_name = col(predictions, "name", "race_name", "grand_prix")
        if p_name:
            gp_by_round.update({int(r): n for r, n in predictions.groupby("round")[p_name].first().items()})
    # Custom scenario labels are taken from the prediction export, not inferred from the official calendar.
    available_rounds = list(range(1, 24))
    def round_label(r):
        gp = gp_by_round.get(int(r), f"Round {int(r)}")
        tag = "ACTUAL" if r <= 15 else "PREDICTION"
        return f"Round {r:02d} · {gp} ({tag})"
    selected_round = st.selectbox("2026 GRAND PRIX", available_rounds, index=15, format_func=round_label)
    gp_title = gp_by_round.get(int(selected_round), f"Round {selected_round}")
    st.markdown(f"### ROUND {selected_round:02d} · {str(gp_title).upper()}" + ("  ·  PREDICTION" if selected_round >= 16 else "  ·  ACTUAL RESULT"))

    if selected_round <= 15:
        race = history[history["round"] == selected_round].copy() if not history.empty else pd.DataFrame()
        if race.empty:
            st.warning("Historical result data for this round is not available. Check data/results.csv and data/races.csv.")
        else:
            race = race.sort_values("actual_position", na_position="last")
            race = race[race["actual_position"].notna()].copy()
            top3 = race.head(3)
            cols = st.columns(3)
            for i, (_, row) in enumerate(top3.iterrows()):
                with cols[i]:
                    team = row.get("team", "")
                    pts = row.get("points", np.nan)
                    st.markdown(f"<div class='podium p{i+1}'><div class='podium-label'>P{i+1} · ACTUAL</div><div class='podium-name'>{row['driver_name']}</div><div class='podium-team'>{team if pd.notna(team) else ''}</div><div class='podium-stat'>Race points: <b>{fmt_num(pts, 0)}</b></div></div>", unsafe_allow_html=True)
            st.subheader("Official race classification")
            view = race[[c for c in ["actual_position", "driver_name", "team", "points"] if c in race.columns]].rename(columns={"actual_position":"Position", "driver_name":"Driver", "team":"Team", "points":"Race points"})
            show_table(view)
    else:
        race = predictions[predictions["round"] == selected_round].copy() if not predictions.empty and "round" in predictions.columns else pd.DataFrame()
        if race.empty:
            st.warning("Future prediction data is missing. Export F1_PostQualifying_Main_Model_R16_R23.csv from your Colab notebook and place it in data/.")
        else:
            rank_col = col(race, "predicted_rank")
            pred_col = col(race, "predicted_position")
            name_col = col(race, "driver_name")
            id_col = col(race, "driverId")
            team_map = get_team_map(drivers, constructors)
            race["Team"] = race[id_col].map(team_map) if id_col and team_map else ""
            race = race.sort_values(rank_col if rank_col else pred_col).reset_index(drop=True)
            if pred_col:
                race["Win likelihood"] = softmax_win_likelihood(race[pred_col])
            else:
                race["Win likelihood"] = softmax_win_likelihood(race[rank_col])
            # Standard Grand Prix points for the finishing-position scenario.
            points_map = {1:25, 2:18, 3:15, 4:12, 5:10, 6:8, 7:6, 8:4, 9:2, 10:1}
            race["Projected GP points"] = race[rank_col].round().map(points_map).fillna(0) if rank_col else 0
            race["Points if winner"] = 25
            top3 = race.head(3)
            cols = st.columns(3)
            for i, (_, row) in enumerate(top3.iterrows()):
                with cols[i]:
                    st.markdown(f"<div class='podium p{i+1}'><div class='podium-label'>PREDICTED P{i+1}</div><div class='podium-name'>{row[name_col]}</div><div class='podium-team'>{row['Team'] if pd.notna(row['Team']) else ''}</div><div class='podium-stat'>Win likelihood: <b>{row['Win likelihood']:.1f}%</b><br>Projected GP points: <b>{row['Projected GP points']:.0f}</b><br>Points if winner: <b>25</b></div></div>", unsafe_allow_html=True)
            st.caption("Win likelihood is a relative score derived from predicted finishing positions. It is not a calibrated statistical probability. Projected points use the standard 25–18–15–12–10–8–6–4–2–1 Grand Prix scale and predicted rank.")
            st.subheader("Projected race order")
            for _, row in race.iloc[3:].iterrows():
                prob = float(row["Win likelihood"])
                st.markdown(f"<div class='driver-line'><div class='pos'>P{int(row[rank_col]) if pd.notna(row[rank_col]) else '—'}</div><div><div class='dname'>{row[name_col]}</div><div class='subtle'>{row['Team'] if pd.notna(row['Team']) else ''}</div></div><div><div class='subtle'>Win likelihood · {prob:.1f}%</div><div class='prob-track'><div class='prob-fill' style='width:{min(max(prob,0),100)}%'></div></div></div><div><div class='subtle'>Projected points</div><b>{row['Projected GP points']:.0f}</b></div><div><div class='subtle'>If winner</div><b>25 pts</b></div></div>", unsafe_allow_html=True)
            if not championship.empty:
                c_name = col(championship, "driver_name")
                c_total = col(championship, "final_projected_points")
                c_current = col(championship, "current_points")
                if c_name and c_total:
                    st.subheader("Projected championship total")
                    points_lookup = championship.set_index(c_name)[c_total].to_dict()
                    current_lookup = championship.set_index(c_name)[c_current].to_dict() if c_current else {}
                    selected_driver = st.selectbox("DRIVER POINTS PREVIEW", race[name_col].astype(str).tolist(), key="points_preview")
                    current_score = pd.to_numeric(pd.Series([current_lookup.get(selected_driver)]), errors="coerce").iloc[0]
                    projected_score = pd.to_numeric(pd.Series([points_lookup.get(selected_driver)]), errors="coerce").iloc[0]
                    p1, p2 = st.columns(2)
                    p1.metric("Projected season total", fmt_num(projected_score, 0))
                    p2.metric("Season points if this driver wins", fmt_num(current_score + 25, 0) if pd.notna(current_score) else "—", "Current points + 25 GP points")

# ============================================================
# 2. CHAMPIONSHIP FORECAST
# ============================================================
elif page == "Championship Forecast":
    st.header("Championship Forecast")
    if championship.empty:
        st.warning("Championship forecast file not found. Add F1_Championship_Forecast.csv to data/.")
    else:
        view = championship.copy()
        name = col(view, "driver_name")
        rank = col(view, "projected_position")
        total = col(view, "final_projected_points")
        current = col(view, "current_points")
        gp = col(view, "projected_gp_points")
        sprint = col(view, "projected_sprint_points")
        if rank:
            view[rank] = pd.to_numeric(view[rank], errors="coerce")
            view = view.sort_values(rank)
        if total:
            view[total] = pd.to_numeric(view[total], errors="coerce")
            top = view.head(10).sort_values(total)
            fig = px.bar(top, x=total, y=name, orientation="h", text=total, color_discrete_sequence=[COLORS["gold"]])
            fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            st.plotly_chart(dark_fig(fig, 440), use_container_width=True)
        k1,k2,k3 = st.columns(3)
        if not view.empty:
            leader = view.iloc[0]
            k1.metric("Projected champion", str(leader[name]) if name else "—")
            k2.metric("Projected final points", fmt_num(leader[total],0) if total else "—")
            k3.metric("Drivers forecast", len(view))
        display_cols = [c for c in [rank,name,current,gp,sprint,total,"projected_total_wins","projected_total_podiums"] if c and c in view.columns]
        show_table(view[display_cols].rename(columns={"projected_position":"Projected position","driver_name":"Driver","current_points":"Current points","projected_gp_points":"Projected GP points","projected_sprint_points":"Projected Sprint points","final_projected_points":"Final projected points","projected_total_wins":"Projected wins","projected_total_podiums":"Projected podiums"}))
        st.caption("Championship totals are projections based on the exported forecast. Sprint points are estimates from the notebook's Sprint projection module.")

# ============================================================
# 3. MODEL EVALUATION
# ============================================================
elif page == "Model Evaluation":
    st.header("Model Evaluation")
    st.markdown("<div class='section-note'>Evaluation values are shown from the notebook exports. Historical validation and future-round comparison are kept distinct.</div>", unsafe_allow_html=True)
    if evaluation.empty:
        st.warning("F1_Model_Evaluation.csv not found. Export the evaluation files from the notebook and place them in data/.")
    else:
        row = evaluation.iloc[0]
        metric_defs = [
            ("Winner accuracy", "winner_accuracy_percent", "%"),
            ("Top-10 accuracy", "top10_accuracy_percent", "%"),
            ("MAE", "MAE", " positions"),
            ("RMSE", "RMSE", " positions"),
            ("R²", "R2_Score", ""),
        ]
        cols = st.columns(5)
        for i,(label,key,suffix) in enumerate(metric_defs):
            if key in evaluation.columns:
                val = pd.to_numeric(pd.Series([row[key]]), errors="coerce").iloc[0]
                cols[i].metric(label, f"{fmt_num(val,2)}{suffix}" if pd.notna(val) else "—")
        st.caption(f"Model: {row.get('model','Post-Qualifying Random Forest')} · Races evaluated: {row.get('races_evaluated','—')} · Matched classified drivers: {row.get('matched_classified_drivers','—')}")
    if not race_comparison.empty:
        st.subheader("Race-wise evaluation")
        round_c = col(race_comparison, "round", "Round")
        winner_c = col(race_comparison, "winner_correct", "Winner Correct")
        top10_c = col(race_comparison, "Top-10 Accuracy (%)", "top10_accuracy_percent")
        if round_c:
            plot_data = race_comparison.copy()
            plot_data[round_c] = pd.to_numeric(plot_data[round_c], errors="coerce")
            if winner_c:
                plot_data["Winner correct"] = plot_data[winner_c].astype(str).str.lower().isin(["true","1","yes","correct"])
                fig = px.bar(plot_data, x=round_c, y="Winner correct", color="Winner correct", color_discrete_map={True:COLORS["green"],False:COLORS["red"]})
                fig.update_layout(yaxis=dict(tickformat=".0%"))
                st.plotly_chart(dark_fig(fig,300), use_container_width=True)
            if top10_c:
                fig2 = px.bar(plot_data, x=round_c, y=top10_c, color_discrete_sequence=[COLORS["gold"]], labels={top10_c:"Top-10 accuracy (%)"})
                st.plotly_chart(dark_fig(fig2,300), use_container_width=True)
        show_table(race_comparison)
    if not driver_comparison.empty:
        st.subheader("Driver-level errors")
        pred = col(driver_comparison, "predicted_position")
        actual = col(driver_comparison, "actual_position")
        if pred and actual:
            d = driver_comparison.copy()
            d[pred] = pd.to_numeric(d[pred], errors="coerce")
            d[actual] = pd.to_numeric(d[actual], errors="coerce")
            d["Absolute position error"] = (d[pred] - d[actual]).abs()
            st.metric("Mean absolute position error", fmt_num(d["Absolute position error"].mean(),2))
            show_table(d.sort_values("Absolute position error", ascending=False).head(20))

# ============================================================
# 4. PREDICTED VS ACTUAL
# ============================================================
elif page == "Predicted vs Actual":
    st.header("Predicted vs Actual")
    if driver_comparison.empty:
        st.warning("Driver comparison file not found. Export F1_Driver_Prediction_Comparison.csv to data/.")
    else:
        d = driver_comparison.copy()
        rnd = col(d, "round")
        name = col(d, "driver_name_predicted", "driver_name", "driver")
        pred_rank = col(d, "predicted_rank")
        actual_pos = col(d, "actual_position")
        if not all([rnd,name,pred_rank,actual_pos]):
            st.error(f"Comparison CSV is missing required fields. Found columns: {list(d.columns)}")
        else:
            d[rnd] = pd.to_numeric(d[rnd], errors="coerce")
            d[pred_rank] = pd.to_numeric(d[pred_rank], errors="coerce")
            d[actual_pos] = pd.to_numeric(d[actual_pos], errors="coerce")
            rounds = sorted(d[rnd].dropna().unique())
            selected = st.selectbox("SELECT ROUND", rounds, format_func=lambda x: f"Round {int(x)} · Prediction vs actual", key="pva_round")
            race = d[d[rnd] == selected].dropna(subset=[actual_pos,pred_rank]).copy()
            p10 = race.nsmallest(10,pred_rank)
            a10 = race.nsmallest(10,actual_pos)
            pset, aset = set(p10[name].map(clean_name)), set(a10[name].map(clean_name))
            overlap = len(pset & aset)
            actual_winner = race.loc[race[actual_pos].idxmin(),name]
            predicted_winner = race.loc[race[pred_rank].idxmin(),name]
            c1,c2,c3 = st.columns(3)
            c1.metric("Top-10 overlap", f"{overlap}/10", f"{overlap*10:.0f}%")
            c2.metric("Winner prediction", "Correct" if clean_name(actual_winner)==clean_name(predicted_winner) else "Incorrect")
            c3.metric("Matched drivers", len(race))
            left,right=st.columns(2)
            with left:
                st.subheader("Predicted Top 10")
                show_table(p10[[name,pred_rank]].rename(columns={name:"Driver",pred_rank:"Predicted rank"}))
            with right:
                st.subheader("Actual Top 10")
                show_table(a10[[name,actual_pos]].rename(columns={name:"Driver",actual_pos:"Actual position"}))
            merged = race[[name,pred_rank,actual_pos]].rename(columns={name:"Driver",pred_rank:"Predicted rank",actual_pos:"Actual position"})
            merged["Absolute error"] = (merged["Predicted rank"]-merged["Actual position"]).abs()
            st.subheader("Driver-by-driver comparison")
            show_table(merged.sort_values("Predicted rank"))
            st.caption("Top-10 overlap = number of common drivers in the predicted and actual Top 10, divided by 10 slots. Future rounds appear here only when actual results have been added.")

# ============================================================
# 5. DRIVER PERFORMANCE TREND
# ============================================================
elif page == "Driver Performance Trend":
    st.header("Driver Performance Trend")
    if history.empty:
        st.warning("Historical race data is missing. Add results.csv, races.csv and drivers.csv to data/.")
    else:
        drivers_available = sorted(history["driver_name"].dropna().unique())
        selected_driver = st.selectbox("SELECT DRIVER", drivers_available)
        d = history[history["driver_name"] == selected_driver].copy().sort_values("round")
        d["actual_position"] = pd.to_numeric(d["actual_position"], errors="coerce")
        d["points"] = pd.to_numeric(d["points"], errors="coerce").fillna(0)
        valid = d.dropna(subset=["actual_position"])
        a,b,c=st.columns(3)
        a.metric("Races classified", len(valid))
        b.metric("Average finish", fmt_num(valid["actual_position"].mean(),2))
        c.metric("Points scored", fmt_num(d["points"].sum(),0))
        if not valid.empty:
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=valid["round"],y=valid["actual_position"],mode="lines+markers+text",text=valid["actual_position"].astype(int).astype(str),textposition="top center",line=dict(color=COLORS["red"],width=3),marker=dict(size=9),name="Finish position"))
            fig.update_layout(xaxis_title="2026 race round",yaxis_title="Finishing position",yaxis=dict(autorange="reversed",dtick=1),xaxis=dict(dtick=1))
            st.plotly_chart(dark_fig(fig,390),use_container_width=True)
        points_fig=px.area(d,x="round",y="points",labels={"round":"Round","points":"Race points"},color_discrete_sequence=[COLORS["gold"]])
        st.plotly_chart(dark_fig(points_fig,300),use_container_width=True)
        show_table(d[["round","race_name","actual_position","points"]].rename(columns={"round":"Round","race_name":"Grand Prix","actual_position":"Finish","points":"Points"}))

# ---------- Data readiness footer ----------
st.divider()
with st.expander("Data files and readiness"):
    expected = [
        "F1_PostQualifying_Main_Model_R16_R23.csv",
        "F1_Championship_Forecast.csv",
        "F1_Model_Evaluation.csv",
        "F1_Race_Wise_Comparison.csv",
        "F1_Driver_Prediction_Comparison.csv",
        "F1_PostQualifying_Winner_Comparison_R16_R23.csv",
        "F1_PostQualifying_Top10_Comparison_R16_R23.csv",
        "F1_2026_R16_R23_Actual_Results.csv",
        "results.csv", "races.csv", "drivers.csv", "constructors.csv", "driver_standings.csv",
    ]
    readiness = pd.DataFrame({"File": expected, "Status": ["Available" if (DATA_DIR/f).exists() else "Missing" for f in expected]})
    show_table(readiness)

st.markdown("<div style='text-align:center;color:#777982;font-size:.76rem;padding:12px 0'>F1 RACE INTELLIGENCE · POST-QUALIFYING RANDOM FOREST · 2026</div>", unsafe_allow_html=True)
