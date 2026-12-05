import streamlit as st
import pandas as pd
import pydeck as pdk
import plotly.express as px


@st.cache_data
def load_dbscan_data():
    df = pd.read_csv("data/dbscan_points.csv")
    df["junction_type"] = df["junction_type"].fillna("None")
    return df


def show_historical_tab():
    df = load_dbscan_data()

    left_col, right_col = st.columns([4, 6], gap="large")

    with left_col:
        st.markdown("#### Historical Filters")
        months = sorted(df["month"].unique())
        selected_months = st.multiselect("Select Month(s)", months, default=months)

        c1, c2 = st.columns(2)
        with c1:
            selected_sev = st.multiselect(
                "Accident Severity", ["Minor", "Major"], default=["Minor", "Major"]
            )
        with c2:
            map_mode = st.radio(
                "Map Layer", ["DBSCAN Hotspots", "Density Heatmap"], horizontal=False
            )

        filtered = df[
            df["month"].isin(selected_months) & df["accident_severity"].isin(selected_sev)
        ]

        total_acc = len(filtered)
        n_clusters = int(filtered[filtered["cluster_id"] != -1]["cluster_id"].nunique())
        hotspot_pts = int((filtered["cluster_id"] != -1).sum())
        noise_pct = ((filtered["cluster_id"] == -1).mean() * 100) if total_acc > 0 else 0.0

        st.markdown("")
        k1, k2 = st.columns(2)
        k1.metric("Total Accidents", f"{total_acc:,}")
        k2.metric("Detected Hotspots", f"{n_clusters:,}")

        k3, k4 = st.columns(2)
        k3.metric("Hotspot Points", f"{hotspot_pts:,}")
        k4.metric("Noise Ratio", f"{noise_pct:.1f}%")

    with right_col:
        view_state = pdk.ViewState(latitude=23.799, longitude=90.415, zoom=11.1, pitch=0)

        if map_mode == "DBSCAN Hotspots":
            hotspot_df = filtered[filtered["cluster_id"] != -1]
            layer = pdk.Layer(
                "ScatterplotLayer",
                data=hotspot_df,
                get_position=["longitude", "latitude"],
                get_radius=45,
                radius_min_pixels=3,
                radius_max_pixels=12,          # Stops circles from getting huge on zoom
                get_fill_color="[239, 68, 68, 120]",  # More transparent so labels show through
                pickable=True,
            )
            tooltip = {
                "html": (
                    "<b>Cluster ID:</b> {cluster_id}<br/>"
                    "<b>Grid ID:</b> {grid_id}<br/>"
                    "<b>Severity:</b> {accident_severity}<br/>"
                    "<b>Weather:</b> {weather_condition} | <b>Time:</b> {time_of_day}"
                ),
                "style": {"backgroundColor": "#0f172a", "color": "#f8fafc"},
            }
        else:
            layer = pdk.Layer(
                "HeatmapLayer",
                data=filtered,
                get_position=["longitude", "latitude"],
                aggregation="SUM",
                radiusPixels=35,
            )
            tooltip = None

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                map_style="https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
                tooltip=tooltip,
            ),
            height=410,
        )

    st.markdown("---")

    # Bottom EDA Charts for Historical Context
    b1, b2 = st.columns(2, gap="large")
    with b1:
        w_df = (
            filtered.groupby(["weather_condition", "accident_severity"])
            .size()
            .reset_index(name="Count")
        )
        fig_w = px.bar(
            w_df,
            x="weather_condition",
            y="Count",
            color="accident_severity",
            barmode="group",
            color_discrete_map={"Minor": "#3b82f6", "Major": "#ef4444"},
            title="Accidents by Weather Condition",
            template="plotly_dark",
        )
        fig_w.update_layout(paper_bgcolor="#131926", plot_bgcolor="#131926", height=320)
        st.plotly_chart(fig_w, use_container_width=True)

    with b2:
        t_df = (
            filtered.groupby(["time_of_day", "accident_severity"])
            .size()
            .reset_index(name="Count")
        )
        fig_t = px.bar(
            t_df,
            x="time_of_day",
            y="Count",
            color="accident_severity",
            barmode="group",
            category_orders={"time_of_day": ["Morning", "Afternoon", "Evening", "Night"]},
            color_discrete_map={"Minor": "#3b82f6", "Major": "#ef4444"},
            title="Accidents by Time of Day",
            template="plotly_dark",
        )
        fig_t.update_layout(paper_bgcolor="#131926", plot_bgcolor="#131926", height=320)
        st.plotly_chart(fig_t, use_container_width=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Historical Hotspots", layout="wide")
    show_historical_tab()