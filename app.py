from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

FIELD_SIZE_METERS = 3.66

st.set_page_config(page_title="FTC Match Vision Analytics", layout="wide")
st.title("🤖 FTC Match Vision Analytics")
st.caption("Dashboard interactiv pentru viteza roboților, poziționare și heatmap 2D")

default_csv = Path("data/match_analytics.csv")
uploaded = st.sidebar.file_uploader("Încarcă match_analytics.csv", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif default_csv.exists():
    df = pd.read_csv(default_csv)
    st.sidebar.success(f"Încărcat automat: `{default_csv}`")
else:
    st.info("Rulează întâi `python main.py` ca să generezi `data/match_analytics.csv`, sau încarcă un CSV din bara din stânga.")
    st.stop()

required_cols = {"frame", "time_s", "robot_id", "x_m", "y_m", "speed_mps"}
if not required_cols.issubset(df.columns):
    st.error(f"CSV-ul trebuie să conțină coloanele: {', '.join(sorted(required_cols))}")
    st.stop()

robot_ids = sorted(df["robot_id"].unique())
selected_ids = st.sidebar.multiselect(
    "Filtrează roboți (ID)",
    options=robot_ids,
    default=robot_ids,
)

fdf = df[df["robot_id"].isin(selected_ids)].copy()
if fdf.empty:
    st.warning("Selectează cel puțin un robot.")
    st.stop()

# Calcul distanță parcursă per robot
def compute_distance(group: pd.DataFrame) -> float:
    g = group.sort_values("frame")
    dx = g["x_m"].diff().fillna(0.0)
    dy = g["y_m"].diff().fillna(0.0)
    return float(np.hypot(dx, dy).sum())

summary_rows = []
for rid, grp in fdf.groupby("robot_id"):
    summary_rows.append(
        {
            "Robot ID": rid,
            "Viteză medie (m/s)": round(grp["speed_mps"].mean(), 2),
            "Viteză maximă (m/s)": round(grp["speed_mps"].max(), 2),
            "Distanță parcursă (m)": round(compute_distance(grp), 2),
            "Cadre detectate": len(grp),
        }
    )
summary_df = pd.DataFrame(summary_rows)

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Roboți urmăriți", len(selected_ids))
c2.metric("Durată meci (s)", round(fdf["time_s"].max() - fdf["time_s"].min(), 1))
c3.metric("Viteză max. globală", f"{fdf['speed_mps'].max():.2f} m/s")
c4.metric("Total cadre logate", len(fdf))

st.subheader("Rezumat per robot")
st.dataframe(summary_df, use_container_width=True, hide_index=True)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Viteză în timp (m/s)")
    pivot_speed = fdf.pivot_table(
        index="time_s", columns="robot_id", values="speed_mps", aggfunc="mean"
    )
    st.line_chart(pivot_speed)

with col_right:
    st.subheader("Heatmap poziții pe teren (3.66m × 3.66m)")
    fig, ax = plt.subplots(figsize=(5, 5))
    h = ax.hist2d(
        fdf["x_m"],
        fdf["y_m"],
        bins=24,
        range=[[0, FIELD_SIZE_METERS], [0, FIELD_SIZE_METERS]],
        cmap="inferno",
    )
    plt.colorbar(h[3], ax=ax, label="Frecvență cadre")
    ax.set_xlim(0, FIELD_SIZE_METERS)
    ax.set_ylim(0, FIELD_SIZE_METERS)
    ax.invert_yaxis()
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    st.pyplot(fig)

with st.expander("Date brute (match_analytics.csv)"):
    st.dataframe(fdf, use_container_width=True, hide_index=True)
    st.download_button(
        "Descarcă CSV filtrat",
        data=fdf.to_csv(index=False).encode("utf-8"),
        file_name="match_analytics_filtered.csv",
        mime="text/csv",
    )
