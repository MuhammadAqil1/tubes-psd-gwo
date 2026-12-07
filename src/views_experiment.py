"""Views for GWO Algorithm, Convergence, Per-Run Analysis, Feature Importance, and Error Analysis."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from src.charts import (
    plot_class_feature_profile,
    plot_confusion_matrices,
    plot_convergence_milestones,
    plot_feature_frequency,
    plot_per_run_comparison,
    plot_prior_studies_comparison,
)
from src.gwo_core import CLASS_SHORT
from src.report_data import (
    CM_BASELINE,
    CM_GWO,
    CM_LABELS,
    CONVERGENCE_MILESTONES,
    FEATURE_DESCRIPTIONS,
    GWO_CONFIG,
    PER_RUN_RESULTS,
    PRIOR_STUDIES,
    WILCOXON_RESULT,
    compute_cm_metrics,
)


def render_gwo_experiment(output_dir: str) -> None:
    """Render Binary GWO design, convergence curve, and 10-run paired results."""
    st.markdown(
        """
        <div class="hero-banner" style="background: linear-gradient(120deg, #F97316 0%, #EC4899 100%);">
            <h2>🐺 Algoritma Binary GWO &amp; Eksperimen 10 Run</h2>
            <p>20 serigala · 50 iterasi · α = 0,95 · 5-Fold Stratified CV · Seed 42–51.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("⚙️ Formula & Parameter Binary GWO", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            '<div class="color-card" style="border-top:4px solid #4F46E5;"><h4 style="color:#4F46E5;">1. Hierarki α, β, δ</h4><p>3 pemimpin terbaik memandu posisi serigala lain (ω).</p></div>',
            unsafe_allow_html=True,
        )
        c2.markdown(
            '<div class="color-card" style="border-top:4px solid #F97316;"><h4 style="color:#F97316;">2. Binerisasi &gt; 0,5</h4><p>Fitur ke-j aktif jika nilai posisi kontinu &gt; 0,5.</p></div>',
            unsafe_allow_html=True,
        )
        c3.markdown(
            '<div class="color-card" style="border-top:4px solid #10B981;"><h4 style="color:#10B981;">3. Elitisme + Cache</h4><p>Evaluasi subset disimpan di cache agar cepat.</p></div>',
            unsafe_allow_html=True,
        )
        st.latex(r"\text{fitness}(S) = 0.95 \cdot (1 - \text{Acc}_{\text{CV}}) + 0.05 \cdot \frac{|S|}{34}")
        cfg_df = pd.DataFrame([{"Parameter": k, "Nilai": str(v)} for k, v in GWO_CONFIG.items()])
        st.dataframe(cfg_df, use_container_width=True, hide_index=True)

    tab_conv, tab_runs, tab_subsets = st.tabs([
        "📉 Kurva Konvergensi",
        "📊 Performa 10 Run",
        "🧬 Subset Fitur Tiap Run",
    ])

    with tab_conv:
        st.plotly_chart(plot_convergence_milestones(CONVERGENCE_MILESTONES), use_container_width=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Milestone Konvergensi")
            st.dataframe(
                CONVERGENCE_MILESTONES.style.format({
                    "mean_fitness": "{:.4f}",
                    "std_fitness": "{:.4f}",
                    "min_fitness": "{:.4f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
        with c2:
            konv_png = os.path.join(output_dir, "konvergensi.png")
            if os.path.exists(konv_png):
                st.markdown("#### Plot Output Notebook")
                st.image(konv_png, use_container_width=True)

    with tab_runs:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GWO Unggul", "3 Run", "Run 2, 5, 6")
        m2.metric("Akurasi Sama", "3 Run", "Run 7, 8, 10")
        m3.metric("Di Bawah Baseline", "4 Run", "Maks -4,05 poin (Run 4)")
        m4.metric("Rata-rata Waktu", f"{PER_RUN_RESULTS['seconds'].mean():.1f} dtk", f"Total {PER_RUN_RESULTS['seconds'].sum():.1f} dtk")

        st.plotly_chart(plot_per_run_comparison(PER_RUN_RESULTS), use_container_width=True)

        display_runs = PER_RUN_RESULTS[[
            "run", "seed", "n_features", "klinis", "histo", "best_fitness",
            "cv_acc", "base_acc", "gwo_acc", "selisih", "seconds"
        ]].copy()
        display_runs.columns = [
            "Run", "Seed", "Fitur", "Klinis", "Histo", "Fitness",
            "CV Acc", "Acc Base", "Acc GWO", "Selisih", "Waktu (dtk)"
        ]
        st.dataframe(
            display_runs.style.format({
                "Fitness": "{:.4f}",
                "CV Acc": "{:.2%}",
                "Acc Base": "{:.2%}",
                "Acc GWO": "{:.2%}",
                "Selisih": "{:+.2%}",
                "Waktu (dtk)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        metrik_png = os.path.join(output_dir, "perbandingan_metrik.png")
        if os.path.exists(metrik_png):
            with st.expander("Lihat Boxplot Asli (`output/perbandingan_metrik.png`)"):
                st.image(metrik_png, use_container_width=True)

    with tab_subsets:
        run_pick = st.selectbox(
            "Pilih Run:",
            options=PER_RUN_RESULTS["run"].tolist(),
            format_func=lambda r: f"Run {r} (Seed {41 + r}) — {PER_RUN_RESULTS.loc[PER_RUN_RESULTS['run']==r, 'n_features'].iloc[0]} fitur · Acc {PER_RUN_RESULTS.loc[PER_RUN_RESULTS['run']==r, 'gwo_acc'].iloc[0]:.2%}",
        )
        row = PER_RUN_RESULTS[PER_RUN_RESULTS["run"] == run_pick].iloc[0]
        feats_list = [
            f.strip().replace(" ", "_") if f.strip() != "band-like infiltrate" else "band-like_infiltrate"
            for f in row["selected_features"].split(",")
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("Fitur Terpilih", f"{int(row['n_features'])} / 34", f"Reduksi {(1 - row['n_features']/34)*100:.1f}%")
        c2.metric("Komposisi", f"{int(row['klinis'])} Klinis · {int(row['histo'])} Histo", "0 Usia")
        c3.metric("Akurasi GWO", f"{row['gwo_acc']:.2%}", f"Baseline {row['base_acc']:.2%}")

        st.dataframe(
            pd.DataFrame({
                "No": range(1, len(feats_list) + 1),
                "Nama Fitur": feats_list,
                "Deskripsi": [FEATURE_DESCRIPTIONS.get(f, "-") for f in feats_list],
            }),
            use_container_width=True,
            hide_index=True,
        )


def render_feature_and_error_analysis(
    df: pd.DataFrame,
    frekuensi_df: pd.DataFrame,
    output_dir: str,
) -> None:
    """Render Feature Selection Frequency, Biomarker Profile, Confusion Matrix, and Error Analysis."""
    st.markdown(
        """
        <div class="hero-banner" style="background: linear-gradient(120deg, #10B981 0%, #0EA5E9 100%);">
            <h2>🎯 Analisis Fitur Terpilih &amp; Error Analysis</h2>
            <p>7 fitur konsensus (≥5/10 run), profil biomarker per kelas, confusion matrix, dan uji Wilcoxon.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_freq, tab_profile, tab_cm, tab_stat = st.tabs([
        "🏆 Frekuensi Fitur",
        "🧬 Penanda per Kelas",
        "🔍 Confusion Matrix",
        "📐 Wilcoxon & Pembanding",
    ])

    with tab_freq:
        f1, f2, f3 = st.columns(3)
        f1.metric("Selalu Terpilih (10/10)", "2 Fitur", "koebner & fibrosis")
        f2.metric("Konsensus (≥5/10)", "7 Fitur", "1 Klinis · 6 Histo")
        f3.metric("Tidak Pernah Dipilih", "age (0/10)", "Usia tereliminasi 100%")

        col_a, col_b = st.columns([1, 1])
        with col_a:
            min_freq = st.slider("Minimal frekuensi terpilih", 0, 10, 1)
        with col_b:
            grp_opts = st.multiselect(
                "Kelompok fitur",
                options=frekuensi_df["kelompok"].unique().tolist(),
                default=frekuensi_df["kelompok"].unique().tolist(),
            )

        filtered_freq = frekuensi_df[
            (frekuensi_df["dipilih_kali"] >= min_freq) & (frekuensi_df["kelompok"].isin(grp_opts))
        ]
        st.plotly_chart(plot_feature_frequency(filtered_freq), use_container_width=True)

        with st.expander("Tabel Lengkap (`output/frekuensi_fitur.csv`) & Gambar Asli"):
            st.dataframe(frekuensi_df, use_container_width=True, hide_index=True)
            freq_png = os.path.join(output_dir, "frekuensi_fitur.png")
            if os.path.exists(freq_png):
                st.image(freq_png, use_container_width=True)

    with tab_profile:
        top_7 = [
            "koebner_phenomenon",
            "fibrosis_of_the_papillary_dermis",
            "disappearance_of_the_granular_layer",
            "perifollicular_parakeratosis",
            "band-like_infiltrate",
            "thinning_of_the_suprapapillary_epidermis",
            "clubbing_of_the_rete_ridges",
        ]
        st.plotly_chart(plot_class_feature_profile(df, top_7, CLASS_SHORT), use_container_width=True)

        cards = [
            ("Chronic Dermatitis (CD)", "#F97316", "fibrosis_of_the_papillary_dermis (2,29)"),
            ("Pityriasis Rubra Pilaris (PRP)", "#EC4899", "perifollicular_parakeratosis (2,05)"),
            ("Lichen Planus (LP)", "#10B981", "band-like_infiltrate (2,72)"),
            ("Psoriasis (Pso)", "#4F46E5", "clubbing (2,12), thinning (2,05), granular (1,20)"),
            ("Pemisah Grup Penyakit", "#0EA5E9", "koebner_phenomenon = 0 pada SD, CD, PRP"),
            ("Seboreic Dermatitis (SD)", "#F59E0B", "Tanpa penanda tunggal (F1 ~86,9%)"),
        ]
        cols = st.columns(3)
        for idx, (cls_name, color, marker) in enumerate(cards):
            with cols[idx % 3]:
                st.markdown(
                    f'<div class="color-card" style="border-left:4px solid {color};"><h4 style="color:{color};">{cls_name}</h4><p>{marker}</p></div>',
                    unsafe_allow_html=True,
                )

    with tab_cm:
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Error Baseline", "37 / 740", "Akurasi 95,00%")
        e2.metric("Total Error GWO", "40 / 740", "Akurasi 94,59%")
        e3.metric("Error Dominan", "PR ↔ SD", "15 kasus (37,5% error GWO)")

        st.plotly_chart(plot_confusion_matrices(CM_BASELINE, CM_GWO, CM_LABELS), use_container_width=True)

        m_base = compute_cm_metrics(CM_BASELINE, CM_LABELS)
        m_gwo = compute_cm_metrics(CM_GWO, CM_LABELS)
        merged = pd.DataFrame({
            "Kelas": m_base["Kelas"],
            "Support": m_base["Support"],
            "Prec (Base)": m_base["Precision"],
            "Rec (Base)": m_base["Recall"],
            "F1 (Base)": m_base["F1-Score"],
            "Prec (GWO)": m_gwo["Precision"],
            "Rec (GWO)": m_gwo["Recall"],
            "F1 (GWO)": m_gwo["F1-Score"],
        })
        st.dataframe(
            merged.style.format({
                "Prec (Base)": "{:.1%}",
                "Rec (Base)": "{:.1%}",
                "F1 (Base)": "{:.1%}",
                "Prec (GWO)": "{:.1%}",
                "Rec (GWO)": "{:.1%}",
                "F1 (GWO)": "{:.1%}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Gambar Confusion Matrix Asli (`output/confusion_*.png`)"):
            c_img1, c_img2 = st.columns(2)
            p_b = os.path.join(output_dir, "confusion_baseline.png")
            p_g = os.path.join(output_dir, "confusion_gwo.png")
            if os.path.exists(p_b):
                c_img1.image(p_b, use_container_width=True)
            if os.path.exists(p_g):
                c_img2.image(p_g, use_container_width=True)

    with tab_stat:
        w1, w2, w3 = st.columns(3)
        w1.metric("Statistik Wilcoxon (W)", f"{WILCOXON_RESULT['statistic']:.1f}", "α = 0,05")
        w2.metric("p-value", f"{WILCOXON_RESULT['p_value']:.4f}", "p > 0,05 (Setara)")
        w3.metric("Pasangan Efektif", f"{WILCOXON_RESULT['effective_pairs']} / 10", "3 run selisih = 0")

        st.plotly_chart(plot_prior_studies_comparison(), use_container_width=True)
        st.dataframe(PRIOR_STUDIES, use_container_width=True, hide_index=True)
