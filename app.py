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
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 10px;
        padding: 0.75rem 1rem;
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
        st.markdown("## 🐺 Tubes PSD Dashboard")
        st.caption(PROJECT_INFO["short_title"])
        st.divider()

        page = st.radio(
            "Navigasi Halaman",
            options=[
                "1. Ringkasan Eksekutif",
                "2. EDA & Preprocessing",
                "3. Algoritma GWO & 10 Run",
                "4. Analisis Fitur & Error",
                "5. Simulasi GWO Live",
                "6. Prototype Prediksi ESD",
            ],
        )

        st.divider()
        st.markdown("**Identitas Proyek**")
        for author in PROJECT_INFO["authors"]:
            st.caption(f"• {author['nama']} (`{author['nim']}`)")
        st.caption(f"{PROJECT_INFO['program']} · {PROJECT_INFO['year']}")
        st.caption(f"Sumber Data: {PROJECT_INFO['dataset_source']}")

    if page.startswith("1."):
        render_overview(df, ringkasan)
    elif page.startswith("2."):
        render_eda(df, features)
    elif page.startswith("3."):
        render_gwo_experiment(OUTPUT_DIR)
    elif page.startswith("4."):
        render_feature_and_error_analysis(df, frekuensi, OUTPUT_DIR)
    elif page.startswith("5."):
        render_live_simulation(df, features)
    elif page.startswith("6."):
        render_prediction_prototype(df, features)


if __name__ == "__main__":
    main()
