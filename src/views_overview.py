"""Views for Executive Overview and Exploratory Data Analysis (EDA) + Preprocessing."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_age_distribution,
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_feature_reduction_donut,
    plot_overview_metrics,
)
from src.gwo_core import CLASS_NAMES, get_feature_groups
from src.report_data import (
    EFFICIENCY_TABLE,
    FEATURE_DESCRIPTIONS,
    PROJECT_INFO,
    SUCCESS_CRITERIA,
    WILCOXON_RESULT,
)


@st.cache_data
def _compute_corr_and_top_pairs(df_json: str, features_tuple: tuple[str, ...]):
    df = pd.read_json(StringIO(df_json), orient="split")
    corr = df[list(features_tuple)].corr()
    corr_pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .reset_index()
    )
    corr_pairs.columns = ["Fitur 1", "Fitur 2", "Korelasi (r)"]
    corr_pairs["|r|"] = corr_pairs["Korelasi (r)"].abs()
    top_corr = corr_pairs.sort_values("|r|", ascending=False).head(10).drop(columns=["|r|"])
    return corr, top_corr


def render_overview(df: pd.DataFrame, ringkasan_df: pd.DataFrame) -> None:
    """Render colorful, visual Executive Summary with minimal prose."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h2>🐺 Binary GWO Feature Selection — Dermatology ESD</h2>
            <p>{PROJECT_INFO['authors'][0]['nama']} ({PROJECT_INFO['authors'][0]['nim']}) &amp;
            {PROJECT_INFO['authors'][1]['nama']} ({PROJECT_INFO['authors'][1]['nim']}) · Sains Data ITERA {PROJECT_INFO['year']}</p>
            <div class="pill-row">
                <span class="pill">📦 366 Pasien · 6 Kelas</span>
                <span class="pill">🧬 34 → 7,8 Fitur (-77,1%)</span>
                <span class="pill">🎯 Akurasi 94,59%</span>
                <span class="pill">📊 Wilcoxon p = 0,6875</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dataset", f"{len(df)} Pasien", "34 Fitur · 6 Kelas")
    k2.metric("Baseline", "95,00%", "± 2,02% (34 fitur)")
    k3.metric("Binary GWO", "94,59%", "-0,41 poin")
    k4.metric("Reduksi Fitur", "77,1%", "Rata-rata 7,8 fitur")
    k5.metric("Wilcoxon", f"p = {WILCOXON_RESULT['p_value']:.4f}", "Setara secara statistik")

    tab_visual, tab_sasaran, tab_efisiensi, tab_metode = st.tabs([
        "📊 Ringkasan Visual",
        "✅ Kriteria Keberhasilan",
        "⚡ Efisiensi",
        "🧭 Alur CRISP-DM",
    ])

    with tab_visual:
        c_chart1, c_chart2 = st.columns([1.2, 1])
        with c_chart1:
            st.plotly_chart(plot_overview_metrics(), use_container_width=True)
        with c_chart2:
            st.plotly_chart(plot_feature_reduction_donut(), use_container_width=True)

        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.markdown("#### Metrik Tersimpan (`output/ringkasan.csv`)")
            st.dataframe(ringkasan_df, use_container_width=True, hide_index=True)
        with c_right:
            st.markdown("#### Rata-Rata Komposisi Fitur")
            comp_df = pd.DataFrame([
                {"Kelompok": "Histopatologi", "Baseline": 22, "GWO": 5.8, "Reduksi": "73,6%"},
                {"Kelompok": "Klinis", "Baseline": 11, "GWO": 2.0, "Reduksi": "81,8%"},
                {"Kelompok": "Usia", "Baseline": 1, "GWO": 0.0, "Reduksi": "100%"},
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with tab_sasaran:
        st.dataframe(SUCCESS_CRITERIA, use_container_width=True, hide_index=True)

    with tab_efisiensi:
        st.dataframe(EFFICIENCY_TABLE, use_container_width=True, hide_index=True)

    with tab_metode:
        phases = [
            ("1. Business Understanding", "#4F46E5", "Diagnosis banding 6 penyakit ESD."),
            ("2. Data Understanding", "#0EA5E9", "366 pasien, 34 fitur, 8 missing age."),
            ("3. Data Preparation", "#10B981", "Median imputer in-pipeline, split 80:20."),
            ("4. Modeling", "#F59E0B", "DT Baseline vs Binary GWO (20×50, 5-CV)."),
            ("5. Evaluation", "#F97316", "10 run berpasangan + uji Wilcoxon."),
            ("6. Deployment", "#EC4899", "Dashboard interaktif Streamlit."),
        ]
        cols = st.columns(3)
        for idx, (title, color, desc) in enumerate(phases):
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="color-card" style="border-top: 4px solid {color};">
                        <h4 style="color:{color};">{title}</h4>
                        <p>{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_eda(df: pd.DataFrame, features: list[str]) -> None:
    """Render Exploratory Data Analysis and Data Preprocessing details."""
    st.markdown(
        """
        <div class="hero-banner" style="background: linear-gradient(120deg, #0EA5E9 0%, #4F46E5 100%);">
            <h2>📊 Exploratory Data Analysis &amp; Preprocessing</h2>
            <p>Profil 366 sampel pasien, distribusi 6 kelas penyakit, dan korelasi 34 fitur.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    missing_total = int(df.isnull().sum().sum())
    dup_total = int(df.duplicated().sum())
    c1.metric("Total Sampel", f"{df.shape[0]}", "UCI Dermatology")
    c2.metric("Total Fitur", f"{len(features)}", "11 Klinis · 22 Histo · 1 Usia")
    c3.metric("Missing Value", f"{missing_total}", "Kolom age (2,19%)")
    c4.metric("Duplikat", f"{dup_total}", "Data bersih")

    tab_dist, tab_corr, tab_prep, tab_raw = st.tabs([
        "📈 Distribusi Kelas & Usia",
        "🔥 Korelasi Fitur",
        "🧹 Preprocessing",
        "📋 Data & Statistik",
    ])

    with tab_dist:
        st.plotly_chart(plot_class_distribution(df, CLASS_NAMES), use_container_width=True)
        st.plotly_chart(plot_age_distribution(df, CLASS_NAMES), use_container_width=True)

        age_valid = df["age"].dropna()
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Rasio Imbalance", "5,6 : 1", "Pso 112 vs PRP 20")
        a2.metric("Mean Usia", f"{age_valid.mean():.1f} thn", f"Std {age_valid.std():.1f}")
        a3.metric("Median Usia", f"{age_valid.median():.0f} thn", f"Rentang {age_valid.min():.0f}–{age_valid.max():.0f}")
        a4.metric("Outlier IQR", "0 sampel", "Semua dalam batas")

    with tab_corr:
        corr, top_corr = _compute_corr_and_top_pairs(df.to_json(orient="split"), tuple(features))
        st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)
        st.markdown("#### Top 10 Pasangan Fitur Berkorelasi Tinggi")
        st.dataframe(
            top_corr.style.format({"Korelasi (r)": "{:.3f}"}),
            use_container_width=True,
            hide_index=True,
        )

    with tab_prep:
        prep_items = pd.DataFrame([
            {"Tahap": "Missing Values", "Kondisi": "8 baris age kosong", "Solusi": "SimpleImputer(median) di Pipeline"},
            {"Tahap": "Outliers", "Kondisi": "0 outlier IQR", "Solusi": "Semua sampel dipertahankan"},
            {"Tahap": "Scaling", "Kondisi": "Skala 0–3 & 0–75", "Solusi": "Tidak perlu (Decision Tree)"},
            {"Tahap": "Imbalance", "Kondisi": "Rasio kelas 5,6:1", "Solusi": "Stratified Split + Macro-F1"},
            {"Tahap": "Split", "Kondisi": "366 sampel", "Solusi": "80:20 (292 latih / 74 uji), 10 seed"},
        ])
        st.dataframe(prep_items, use_container_width=True, hide_index=True)

    with tab_raw:
        col_f1, col_f2 = st.columns([1, 1])
        with col_f1:
            selected_classes = st.multiselect(
                "Filter Kelas",
                options=list(CLASS_NAMES.keys()),
                default=list(CLASS_NAMES.keys()),
                format_func=lambda k: f"{k} — {CLASS_NAMES[k]}",
            )
        with col_f2:
            group_filter = st.multiselect(
                "Filter Kelompok",
                options=["Klinis", "Histopatologi", "Usia"],
                default=["Klinis", "Histopatologi", "Usia"],
            )

        filtered_df = df[df["class"].isin(selected_classes)].copy()
        filtered_df.insert(0, "nama_penyakit", filtered_df["class"].map(CLASS_NAMES))
        st.dataframe(filtered_df, use_container_width=True, height=280)

        groups = get_feature_groups(features)
        desc = df[features].describe().T[["count", "mean", "std", "min", "50%", "max"]].reset_index()
        desc.columns = ["Fitur", "Count", "Mean", "Std", "Min", "Median", "Max"]
        desc["Kelompok"] = groups
        desc["Deskripsi"] = desc["Fitur"].map(lambda x: FEATURE_DESCRIPTIONS.get(x, "-"))
        desc = desc[desc["Kelompok"].isin(group_filter)]
        st.dataframe(
            desc[["Fitur", "Kelompok", "Count", "Mean", "Std", "Median", "Min", "Max", "Deskripsi"]]
            .style.format({"Count": "{:.0f}", "Mean": "{:.2f}", "Std": "{:.2f}", "Median": "{:.1f}", "Min": "{:.0f}", "Max": "{:.0f}"}),
            use_container_width=True,
            hide_index=True,
        )
