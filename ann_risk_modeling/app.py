import streamlit as st
from tab_historical import show_historical_tab
from tab_predictions import show_predictions_tab

st.set_page_config(
    page_title="Dhaka Spatio-Temporal Road Accident Hotspot & Risk System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS to match the sleek dark dashboard cards and tabs
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
        max-width: 96%;
    }
    div[data-testid="stMetric"] {
        background-color: #131926;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        color: #94a3b8;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1e293b;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #131926;
        border: 1px solid #1e293b;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-bottom: 2px solid #3b82f6 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## Dhaka Spatio-Temporal Road Accident Hotspot & Risk System")

tab1, tab2 = st.tabs(
    [
        "Historical Hotspots & Density (DBSCAN)",
        "Future Risk Prediction (ANN)",
    ]
)

with tab1:
    show_historical_tab()

with tab2:
    show_predictions_tab()