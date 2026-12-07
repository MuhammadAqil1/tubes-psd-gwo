"""Views for Executive Overview and Exploratory Data Analysis (EDA) + Preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_age_distribution,
    plot_class_distribution,
    plot_correlation_heatmap,
)
from src.gwo_core import CLASS_NAMES, get_feature_groups
from src.report_data import (
    EFFICIENCY_TABLE,
    FEATURE_DESCRIPTIONS,
    PROJECT_INFO,
    SUCCESS_CRITERIA,
    WILCOXON_RESULT,
)


def render_overview(df: pd.DataFrame, ringkasan_df: pd.DataFrame) -> None:
    """Render Executive Summary, KPIs, CRISP-DM workflow, and efficiency analysis."""
    st.markdown(f"### {PROJECT_INFO['title']}")
    st.caption(
        f"**Tim Penyusun:** {PROJECT_INFO['authors'][0]['nama']} ({PROJECT_INFO['authors'][0]['nim']}) & "
        f"{PROJECT_INFO['authors'][1]['nama']} ({PROJECT_INFO['authors'][1]['nim']}) · "
        f"{PROJECT_INFO['program']} ({PROJECT_INFO['year']})"
    )

    # Top KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dataset Dermatology", f"{len(df)} Pasien", "34 Fitur · 6 Kelas")
    k2.metric("Akurasi Baseline", "95,00%", "± 2,02% (34 fitur)")
    k3.metric("Akurasi GWO", "94,59%", "-0,41 poin vs baseline")
    k4.metric("Reduksi Fitur", "77,1%", "34 → 7,8 fitur rata-rata")
    k5.metric("Uji Wilcoxon", f"p = {WILCOXON_RESULT['p_value']:.4f}", "Tidak signifikan (α=0,05)")

    st.info(
        "**Kesimpulan Utama:** Binary Grey Wolf Optimizer (GWO) berhasil memangkas dimensi dataset "
        "Dermatology dari **34 fitur menjadi rata-rata 7,8 fitur** (6–11 fitur; output CSV tersimpan: `7,9 ± 1,9`), "
        "sambil mempertahankan akurasi Decision Tree di **94,59%** dibandingkan baseline **95,00%** "
        "(selisih -0,41 poin persentase, tidak berbeda signifikan menurut uji Wilcoxon *p* = 0,6875)."
    )

    tab_ringkasan, tab_sasaran, tab_efisiensi, tab_metode = st.tabs([
        "Ringkasan Output Tersimpan",
        "Kriteria Keberhasilan",
        "Analisis Efisiensi & Dampak",
        "Metodologi CRISP-DM",
    ])

    with tab_ringkasan:
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.markdown("#### Ringkasan Metrik (`output/ringkasan.csv`)")
            st.dataframe(ringkasan_df, use_container_width=True, hide_index=True)
            st.caption(
                "Catatan konsistensi: Notebook & Laporan Bab 3 mencatat rata-rata 7,8 ± 1,9 fitur dari 10 run, "
                "sedangkan file `output/ringkasan.csv` mencatat 7,9 ± 1,9 dari eksekusi ekspor akhir."
            )
        with c_right:
            st.markdown("#### Komposisi Rata-Rata Fitur Terpilih")
            comp_df = pd.DataFrame([
                {"Kelompok": "Histopatologi", "Baseline": 22, "Rata-rata GWO": 5.8, "Reduksi": "73,6%"},
                {"Kelompok": "Klinis (tanpa usia)", "Baseline": 11, "Rata-rata GWO": 2.0, "Reduksi": "81,8%"},
                {"Kelompok": "Usia", "Baseline": 1, "Rata-rata GWO": 0.0, "Reduksi": "100,0%"},
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with tab_sasaran:
        st.markdown("#### Pencapaian Sasaran & Kriteria Keberhasilan Teknis (Tabel 4.3)")
        st.dataframe(SUCCESS_CRITERIA, use_container_width=True, hide_index=True)

    with tab_efisiensi:
        st.markdown("#### Estimasi Manfaat Efisiensi Pengamatan & Komputasi (Tabel 4.5)")
        st.dataframe(EFFICIENCY_TABLE, use_container_width=True, hide_index=True)
        st.caption(
            "Rata-rata 5,8 dari 7,8 fitur terpilih adalah fitur histopatologi, sehingga biopsi tetap diperlukan, "
            "namun jumlah parameter pengamatan klinis & mikroskopik per pasien jauh lebih ringkas."
        )

    with tab_metode:
        phases = [
            ("1. Business Understanding", "Diagnosis banding 6 penyakit eritemato-skuamosa (ESD) sulit karena kemiripan gejala klinis & histopatologi."),
            ("2. Data Understanding", "Dataset Dermatology UCI (366 pasien, 34 fitur, 6 kelas, 8 nilai hilang pada usia)."),
            ("3. Data Preparation", "Imputasi median pada `age` di dalam `Pipeline`, stratifikasi train-test split 80:20 (10 seed: 42–51)."),
            ("4. Modeling", "Baseline Decision Tree (34 fitur) vs Binary GWO wrapper (20 serigala, 50 iterasi, α=0,95, 5-fold CV)."),
            ("5. Evaluation", "Evaluasi berpasangan 10 run: Akurasi, Macro-F1, Weighted-F1, Confusion Matrix agregat, Uji Wilcoxon."),
            ("6. Deployment", "Prototype notebook Colab + 6 output CSV/grafik, kini disajikan dalam dashboard interaktif Streamlit."),
        ]
        for title, desc in phases:
            st.markdown(f"- **{title}:** {desc}")


def render_eda(df: pd.DataFrame, features: list[str]) -> None:
    """Render Exploratory Data Analysis and Data Preprocessing details."""
    st.markdown("### Exploratory Data Analysis (EDA) & Preprocessing")

    c1, c2, c3, c4 = st.columns(4)
    missing_total = int(df.isnull().sum().sum())
    dup_total = int(df.duplicated().sum())
    c1.metric("Jumlah Baris", f"{df.shape[0]}")
    c2.metric("Jumlah Fitur", f"{len(features)}", "11 Klinis · 22 Histo · 1 Usia")
    c3.metric("Missing Values", f"{missing_total}", "Seluruhnya di kolom age (2,19%)")
    c4.metric("Baris Duplikat", f"{dup_total}", "Tidak ada data ganda")

    tab_dist, tab_corr, tab_prep, tab_raw = st.tabs([
        "Distribusi Kelas & Usia",
        "Korelasi Antarfitur",
        "Preprocessing & Anti-Leakage",
        "Eksplorasi Dataset & Statistik",
    ])

    with tab_dist:
        st.plotly_chart(plot_class_distribution(df, CLASS_NAMES), use_container_width=True)
        st.caption(
            "Rasio ketidakseimbangan kelas terbesar terhadap terkecil adalah **5,6 : 1** "
            "(Psoriasis = 112 sampel vs Pityriasis rubra pilaris = 20 sampel). "
            "Oleh karena itu, pembagian data memakai stratifikasi dan evaluasi menyertakan Macro-F1."
        )
        st.plotly_chart(plot_age_distribution(df, CLASS_NAMES), use_container_width=True)

        age_valid = df["age"].dropna()
        q1, q3 = age_valid.quantile(0.25), age_valid.quantile(0.75)
        iqr = q3 - q1
        st.markdown(
            f"**Statistik Usia (`n={len(age_valid)}`):** Mean = `{age_valid.mean():.2f}`, "
            f"Std = `{age_valid.std():.2f}`, Median = `{age_valid.median():.1f}`, "
            f"Rentang = `{age_valid.min():.0f}–{age_valid.max():.0f}` tahun. "
            f"Batas outlier IQR = `[{q1 - 1.5 * iqr:.1f}, {q3 + 1.5 * iqr:.1f}]` → **0 outlier**."
        )

    with tab_corr:
        corr = df[features].corr()
        st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)

        corr_pairs = (
            corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            .stack()
            .reset_index()
        )
        corr_pairs.columns = ["Fitur 1", "Fitur 2", "Korelasi (r)"]
        corr_pairs["|r|"] = corr_pairs["Korelasi (r)"].abs()
        top_corr = corr_pairs.sort_values("|r|", ascending=False).head(10).drop(columns=["|r|"])
        st.markdown("#### 10 Pasangan Fitur dengan Korelasi Tertinggi")
        st.dataframe(
            top_corr.style.format({"Korelasi (r)": "{:.3f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Beberapa fitur histopatologi memiliki korelasi sangat tinggi (|r| > 0,9), "
            "menunjukkan adanya redundansi informasi sehingga reduksi dimensi oleh GWO sangat relevan."
        )

    with tab_prep:
        st.markdown("#### Strategi Preprocessing pada Pipeline")
        prep_items = pd.DataFrame([
            {
                "Tahap": "Missing Values",
                "Temuan": "8 nilai hilang pada kolom `age` (2,19% baris; 5 di train & 3 di test pada seed 42)",
                "Penanganan": "`SimpleImputer(strategy='median')` di dalam `sklearn.pipeline.Pipeline` agar median hanya dipelajari dari data latih per fold.",
            },
            {
                "Tahap": "Deteksi Outliers",
                "Temuan": "Fitur ordinal 0–3 terbatas rentangnya; usia 0–75 berada dalam batas IQR [-12,1; 86,9]",
                "Penanganan": "Tidak ada sampel yang dibuang.",
            },
            {
                "Tahap": "Feature Scaling",
                "Temuan": "Skala fitur berbeda (0–3 vs usia 0–75)",
                "Penanganan": "Tidak diterapkan karena `DecisionTreeClassifier` invarian terhadap skala monotonik.",
            },
            {
                "Tahap": "Imbalanced Data",
                "Temuan": "Rasio 5,6 : 1 (Kelas 1: 112 vs Kelas 6: 20)",
                "Penanganan": "Stratified train-test split (80:20) & Stratified 5-Fold CV + pelaporan Macro-F1 (tanpa SMOTE sintetis).",
            },
            {
                "Tahap": "Train-Test Split",
                "Temuan": "366 sampel total",
                "Penanganan": "292 data latih (80%) & 74 data uji (20%), diulang 10 kali secara berpasangan (seed 42–51).",
            },
        ])
        st.dataframe(prep_items, use_container_width=True, hide_index=True)

    with tab_raw:
        col_f1, col_f2 = st.columns([1, 1])
        with col_f1:
            selected_classes = st.multiselect(
                "Filter Kelas Penyakit",
                options=list(CLASS_NAMES.keys()),
                default=list(CLASS_NAMES.keys()),
                format_func=lambda k: f"{k} — {CLASS_NAMES[k]}",
            )
        with col_f2:
            group_filter = st.multiselect(
                "Filter Kelompok Fitur (untuk statistik)",
                options=["Klinis", "Histopatologi", "Usia"],
                default=["Klinis", "Histopatologi", "Usia"],
            )

        filtered_df = df[df["class"].isin(selected_classes)].copy()
        filtered_df.insert(0, "nama_penyakit", filtered_df["class"].map(CLASS_NAMES))
        st.markdown(f"**Data Sampel ({len(filtered_df)} baris):**")
        st.dataframe(filtered_df, use_container_width=True, height=300)

        groups = get_feature_groups(features)
        desc = df[features].describe().T[["count", "mean", "std", "min", "50%", "max"]].reset_index()
        desc.columns = ["Fitur", "Count", "Mean", "Std", "Min", "Median", "Max"]
        desc["Kelompok"] = groups
        desc["Deskripsi"] = desc["Fitur"].map(lambda x: FEATURE_DESCRIPTIONS.get(x, "-"))
        desc = desc[desc["Kelompok"].isin(group_filter)]
        st.markdown("#### Statistik Deskriptif 34 Fitur")
        st.dataframe(
            desc[["Fitur", "Kelompok", "Count", "Mean", "Std", "Median", "Min", "Max", "Deskripsi"]]
            .style.format({"Count": "{:.0f}", "Mean": "{:.2f}", "Std": "{:.2f}", "Median": "{:.1f}", "Min": "{:.0f}", "Max": "{:.0f}"}),
            use_container_width=True,
            hide_index=True,
        )
