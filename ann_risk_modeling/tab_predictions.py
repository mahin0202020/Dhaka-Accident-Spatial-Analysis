import os
import streamlit as st
import pandas as pd
import pydeck as pdk
import plotly.express as px


@st.cache_data
def load_major_counts():
    if os.path.exists("data/dhaka_grid_month_updated.csv"):
        return pd.read_csv(
            "data/dhaka_grid_month_updated.csv",
            usecols=["grid_id", "month", "major_count"],
        )
    return None



LAT_HALF = 0.0045 / 2.0
LON_HALF = 0.0049 / 2.0

RISK_ORDER = ["Low", "Moderate", "High", "Very High"]
RISK_COLORS_RGBA = {
    "Low": [34, 197, 94, 155],        # Green
    "Moderate": [234, 179, 8, 165],   # Yellow
    "High": [249, 115, 22, 185],      # Orange
    "Very High": [220, 38, 38, 210],  # Red
}
RISK_COLORS_HEX = {
    "Low": "#22c55e",
    "Moderate": "#eab308",
    "High": "#f97316",
    "Very High": "#dc2626",
}


@st.cache_data
def load_predictions():
    path = (
        "data/final_risk_predictions.csv"
        if os.path.exists("data/final_risk_predictions.csv")
        else "data/baseline_risk_predictions.csv"
    )
    df = pd.read_csv(path)
    df["high_risk_prob"] = (df["prob_high"] + df["prob_very_high"]).round(4)
    return df


@st.cache_data
def load_hotspot_count():
    if os.path.exists("data/dbscan_points.csv"):
        pts = pd.read_csv("data/dbscan_points.csv", usecols=["cluster_id"])
        return int(pts[pts["cluster_id"] != -1]["cluster_id"].nunique())
    return 483


@st.cache_data
def load_monthly_volatility():
    if os.path.exists("data/dhaka_grid_month_updated.csv"):
        g = pd.read_csv("data/dhaka_grid_month_updated.csv", usecols=["month", "accident_count"])
        return g.groupby("month", as_index=False)["accident_count"].mean().rename(
            columns={"accident_count": "avg_accidents"}
        )
    return None


def make_grid_polygon(row):
    lat, lon = row["lat_center"], row["lon_center"]
    return [
        [lon - LON_HALF, lat - LAT_HALF],
        [lon + LON_HALF, lat - LAT_HALF],
        [lon + LON_HALF, lat + LAT_HALF],
        [lon - LON_HALF, lat + LAT_HALF],
    ]


def show_predictions_tab():
    df = load_predictions()
    total_hotspots = load_hotspot_count()

    # ==================== TOP ROW: Controls & KPIs (Left) | Dhaka Grid Map (Right) ====================
    left_col, right_col = st.columns([4, 6], gap="large")

    with left_col:
        st.markdown("#### Controls & Filters")
        c1, c2 = st.columns(2)
        with c1:
            months = sorted(df["month"].unique())
            selected_month = st.selectbox("Select Month", months, index=len(months) - 1)
        with c2:
            selected_risks = st.multiselect(
                "Risk Categories",
                RISK_ORDER,
                default=RISK_ORDER,
            )

        min_acc = st.slider(
            "Minimum Accident Count Filter",
            min_value=0,
            max_value=int(df["accident_count"].max()),
            value=0,
            step=5,
        )

        # Filtered dataframe for selected month
        month_df = df[df["month"] == selected_month].copy()
        filtered = month_df[
            month_df["predicted_risk"].isin(selected_risks)
            & (month_df["accident_count"] >= min_acc)
        ].copy()

        # KPI Metrics (2x2 Grid)
        total_cells = len(month_df)
        high_very_high = int(month_df["predicted_risk"].isin(["High", "Very High"]).sum())
        avg_accidents = month_df["accident_count"].mean()

        st.markdown("")
        k1, k2 = st.columns(2)
        k1.metric("Total Grid Cells Predicted", f"{total_cells:,}")
        k2.metric("High / Very High Risk Zones", f"{high_very_high:,}")

        k3, k4 = st.columns(2)
        k3.metric("Avg Accidents / Grid Cell", f"{avg_accidents:.1f}")
        k4.metric("Key Spatial Hotspots (DBSCAN)", f"{total_hotspots:,}")

    with right_col:
        # Build 500m x 500m square polygons for the map
        map_df = filtered.copy()
        map_df["polygon"] = map_df.apply(make_grid_polygon, axis=1)
        map_df["fill_color"] = map_df["predicted_risk"].map(RISK_COLORS_RGBA)

        layer = pdk.Layer(
            "PolygonLayer",
            data=map_df,
            get_polygon="polygon",
            get_fill_color="fill_color",
            get_line_color=[15, 23, 42, 120],
            line_width_min_pixels=1,
            pickable=True,
            auto_highlight=True,
        )

        view_state = pdk.ViewState(
            latitude=23.799,
            longitude=90.415,
            zoom=11.1,
            pitch=0,
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                map_style="https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
                tooltip={
                    "html": (
                        "<b>Grid ID:</b> {grid_id}<br/>"
                        "<b>Predicted Risk:</b> {predicted_risk}<br/>"
                        "<b>Actual Risk:</b> {actual_risk}<br/>"
                        "<b>Actual Accidents:</b> {accident_count}<br/>"
                        
                    ),
                    "style": {"backgroundColor": "#0f172a", "color": "#f8fafc"},
                },
            ),
            height=410,
        )

        # Compact inline legend under map
        st.markdown(
            """
            <div style="display:flex; gap:18px; font-size:0.85rem; color:#cbd5e1; margin-top:-8px;">
                <span><span style="color:#dc2626;">■</span> Very High Risk</span>
                <span><span style="color:#f97316;">■</span> High Risk</span>
                <span><span style="color:#eab308;">■</span> Moderate Risk</span>
                <span><span style="color:#22c55e;">■</span> Low Risk</span>
                <span style="margin-left:auto; color:#64748b;">500m × 500m Grid Resolution</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ==================== BOTTOM ROW: Top 15 Table (Left) | Dual Charts (Right) ====================
    bot_left, bot_right = st.columns([4, 6], gap="large")

    with bot_left:
        st.markdown(f"#### Top 15 Highest-Risk Grid Cells (Month {selected_month})")
        top15 = (
            month_df.sort_values(["prob_very_high", "accident_count"], ascending=False)
            .head(15)
            .copy()
        )
        top15["Coordinates"] = (
            top15["lat_center"].round(4).astype(str) + ", " + top15["lon_center"].round(4).astype(str)
        )

        major_df = load_major_counts()
        if major_df is not None:
            top15 = top15.merge(major_df, on=["grid_id", "month"], how="left").fillna(0)
            top15["major_count"] = top15["major_count"].astype(int)
            display_df = top15[
                ["grid_id", "Coordinates", "accident_count", "major_count", "predicted_risk"]
            ].rename(
                columns={
                    "grid_id": "Grid ID",
                    "accident_count": "Actual Count",
                    "major_count": "Major Accidents",
                    "predicted_risk": "Predicted",
                }
            )
        else:
            display_df = top15[
                ["grid_id", "Coordinates", "accident_count", "actual_risk", "predicted_risk"]
            ].rename(
                columns={
                    "grid_id": "Grid ID",
                    "accident_count": "Actual Count",
                    "actual_risk": "Actual Risk",
                    "predicted_risk": "Predicted",
                }
            )

        st.dataframe(display_df, use_container_width=True, hide_index=True, height=330)

    with bot_right:
        st.markdown("#### Monthly Risk Trend & Distribution")
        ch1, ch2 = st.columns(2)

        with ch1:
            # Predicted Risk Category Share (Donut Chart)
            pred_c = (
                month_df["predicted_risk"]
                .value_counts()
                .reindex(RISK_ORDER, fill_value=0)
                .reset_index()
            )
            pred_c.columns = ["Risk", "Count"]

            fig_donut = px.pie(
                pred_c,
                names="Risk",
                values="Count",
                hole=0.52,
                color="Risk",
                color_discrete_map=RISK_COLORS_HEX,
                category_orders={"Risk": RISK_ORDER},
                title=f"Predicted Risk Share (Month {selected_month})",
                template="plotly_dark",
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent")
            fig_donut.update_layout(
                paper_bgcolor="#131926",
                plot_bgcolor="#131926",
                margin=dict(l=10, r=10, t=40, b=10),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with ch2:
            # Monthly Mean Accidents Line Chart (12-month trend)
            vol_df = load_monthly_volatility()
            if vol_df is not None:
                fig_line = px.line(
                    vol_df,
                    x="month",
                    y="avg_accidents",
                    markers=True,
                    title="Monthly Mean Accidents / Grid Cell",
                    template="plotly_dark",
                )
                fig_line.update_traces(line_color="#ef4444", line_width=2.5)
                fig_line.update_xaxes(dtick=1, title="Month")
                fig_line.update_yaxes(title="Avg Accidents")
            else:
                eval_trend = df.groupby("month", as_index=False)["accident_count"].mean()
                fig_line = px.line(
                    eval_trend,
                    x="month",
                    y="accident_count",
                    markers=True,
                    title="Evaluation Months Mean Accidents",
                    template="plotly_dark",
                )
                fig_line.update_traces(line_color="#ef4444", line_width=2.5)

            fig_line.update_layout(
                paper_bgcolor="#131926",
                plot_bgcolor="#131926",
                margin=dict(l=10, r=10, t=40, b=10),
                height=320,
            )
            st.plotly_chart(fig_line, use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Future Risk Prediction", layout="wide")
    show_predictions_tab()