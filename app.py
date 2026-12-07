"""Streamlit Dashboard — Tugas Besar Proyek Sains Data (Tubes PSD).

Seleksi Fitur Menggunakan Binary Grey Wolf Optimizer (GWO) untuk Klasifikasi
Penyakit Eritemato-Skuamosa pada Dataset Dermatology.
"""

from __future__ import annotations

import os
import streamlit as st

from src.gwo_core import load_data
from src.report_data import PROJECT_INFO, load_saved_outputs
from src.views_experiment import render_feature_and_error_analysis, render_gwo_experiment
from src.views_interactive import render_live_simulation, render_prediction_prototype
from src.views_overview import render_eda, render_overview

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DATA_PATH = os.path.join(OUTPUT_DIR, "dermatology.csv")

st.set_page_config(
    page_title="Dashboard Tubes PSD — Binary GWO Dermatology",
    page_icon="🐺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }

    /* Sidebar gradient accent */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%);
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stCaption {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(148, 163, 184, 0.25);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        border: 1px solid #E2E8F0;
        border-left: 5px solid #4F46E5;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetric"] label {
        font-weight: 600;
        color: #475569 !important;
    }

    /* Pill tabs */
    button[data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        padding: 0.5rem 1rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(79, 70, 229, 0.10);
        color: #4F46E5 !important;
    }

    /* Reusable hero & colored cards */
    .hero-banner {
        background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        color: #FFFFFF;
        padding: 1.2rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.22);
    }
    .hero-banner h2 {
        margin: 0 0 0.35rem 0;
        font-size: 1.35rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.92rem;
        opacity: 0.94;
        color: #F8FAFC;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.65rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .color-card {
        border-radius: 12px;
        padding: 0.9rem 1rem;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.65rem;
    }
    .color-card h4 {
        margin: 0 0 0.25rem 0;
        font-size: 0.96rem;
    }
    .color-card p {
        margin: 0;
        font-size: 0.86rem;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_all_data():
    df, features = load_data(DATA_PATH)
    ringkasan, frekuensi = load_saved_outputs(OUTPUT_DIR)
    return df, features, ringkasan, frekuensi


def main() -> None:
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset tidak ditemukan di `{DATA_PATH}`.")
        st.stop()

    df, features, ringkasan, frekuensi = get_all_data()

    with st.sidebar:
        st.markdown("## 🐺 Tubes PSD")
        st.caption("Binary GWO · Dermatology ESD")
        st.divider()

        page = st.radio(
            "Navigasi",
            options=[
                "🏠 Ringkasan Eksekutif",
                "📊 EDA & Preprocessing",
                "🐺 Algoritma GWO & 10 Run",
                "🎯 Analisis Fitur & Error",
                "⚡ Simulasi GWO Live",
                "🩺 Prototype Prediksi",
            ],
        )

        st.divider()
        st.markdown("**Tim Penyusun**")
        for author in PROJECT_INFO["authors"]:
            st.caption(f"• {author['nama']} (`{author['nim']}`)")
        st.caption(f"Sains Data ITERA · {PROJECT_INFO['year']}")

    if page.startswith("🏠"):
        render_overview(df, ringkasan)
    elif page.startswith("📊"):
        render_eda(df, features)
    elif page.startswith("🐺"):
        render_gwo_experiment(OUTPUT_DIR)
    elif page.startswith("🎯"):
        render_feature_and_error_analysis(df, frekuensi, OUTPUT_DIR)
    elif page.startswith("⚡"):
        render_live_simulation(df, features)
    elif page.startswith("🩺"):
        render_prediction_prototype(df, features)


if __name__ == "__main__":
    main()
