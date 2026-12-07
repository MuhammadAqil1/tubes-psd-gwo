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
    st.markdown("### Algoritma Binary Grey Wolf Optimizer (GWO) & Eksperimen 10 Run")

    with st.expander("Arsitektur & Formulasi Matematis Binary GWO", expanded=False):
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown(
                """
                - **Hierarki Kepemimpinan:** Solusi terbaik ke-1, ke-2, dan ke-3 berturut-turut disebut
                  **Alpha (α)**, **Beta (β)**, dan **Delta (δ)**; sisanya **Omega (ω)**.
                - **Pembaruan Posisi:** Setiap serigala bergerak menuju rata-rata posisi yang diarahkan oleh α, β, δ
                  dengan parameter kendali $a = 2 - 2t/T$ (menurun linear dari 2 ke 0), lalu di-*clip* ke $[0, 1]$.
                - **Binerisasi & Elitisme:** Fitur ke-$j$ dipilih jika posisi kontinu $> 0{,}5$.
                  Tiga pemimpin baru dipilih dari gabungan populasi + pemimpin sebelumnya (elitisme) + *cache* evaluasi subset.
                """
            )
            st.latex(r"\text{fitness}(S) = \alpha \cdot (1 - \text{Acc}_{\text{CV}}) + (1 - \alpha) \cdot \frac{|S|}{N}")
            st.caption("Dengan α = 0,95, N = 34 fitur, CV = Stratified 5-Fold pada data latih, dan penalti 2,0 untuk subset kosong.")
        with c2:
            cfg_df = pd.DataFrame(
                [{"Parameter": k, "Nilai": str(v)} for k, v in GWO_CONFIG.items()]
            )
            st.dataframe(cfg_df, use_container_width=True, hide_index=True)

    tab_conv, tab_runs, tab_subsets = st.tabs([
        "Kurva Konvergensi",
        "Performa Per-Run (10 Run)",
        "Subset Fitur Terpilih Tiap Run",
    ])

    with tab_conv:
        st.plotly_chart(plot_convergence_milestones(CONVERGENCE_MILESTONES), use_container_width=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Tabel Nilai Konvergensi (Tabel B.3 Laporan)")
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
                st.markdown("#### Grafik Asli Output Notebook (`output/konvergensi.png`)")
                st.image(konv_png, use_container_width=True)

        st.caption(
            "Rata-rata fitness terbaik turun tajam dari **0,0663** (iterasi 1) menjadi **0,0402** (iterasi 10), "
            "lalu melandai dan stabil di **0,0333** sejak iterasi ke-34. Seluruh run mencapai konvergensi antara iterasi 11–34."
        )

    with tab_runs:
        st.plotly_chart(plot_per_run_comparison(PER_RUN_RESULTS), use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GWO Unggul dari Baseline", "3 Run", "Run 2, 5, 6")
        m2.metric("Akurasi Sama", "3 Run", "Run 7, 8, 10")
        m3.metric("GWO di Bawah Baseline", "4 Run", "Penurunan maks. 4,05 poin (Run 4)")
        m4.metric("Rata-rata Waktu Eksekusi", f"{PER_RUN_RESULTS['seconds'].mean():.1f} dtk/run", f"Total {PER_RUN_RESULTS['seconds'].sum():.1f} detik")

        display_runs = PER_RUN_RESULTS[[
            "run", "seed", "n_features", "klinis", "histo", "best_fitness",
            "cv_acc", "base_acc", "gwo_acc", "selisih", "seconds"
        ]].copy()
        display_runs.columns = [
            "Run", "Seed", "Jml Fitur", "Klinis", "Histo", "Best Fitness",
            "CV Acc (Latih)", "Acc Baseline", "Acc GWO", "Selisih (GWO-Base)", "Waktu (dtk)"
        ]
        st.dataframe(
            display_runs.style.format({
                "Best Fitness": "{:.4f}",
                "CV Acc (Latih)": "{:.2%}",
                "Acc Baseline": "{:.2%}",
                "Acc GWO": "{:.2%}",
                "Selisih (GWO-Base)": "{:+.2%}",
                "Waktu (dtk)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        metrik_png = os.path.join(output_dir, "perbandingan_metrik.png")
        if os.path.exists(metrik_png):
            with st.expander("Lihat Gambar Boxplot Asli (`output/perbandingan_metrik.png`)"):
                st.image(metrik_png, use_container_width=True)

    with tab_subsets:
        st.markdown("#### Daftar Subset Fitur Terpilih Setiap Run (Tabel B.1 Laporan)")
        run_pick = st.selectbox(
            "Inspeksi detail subset Run ke-",
            options=PER_RUN_RESULTS["run"].tolist(),
            format_func=lambda r: f"Run {r} (Seed {41 + r}) — {PER_RUN_RESULTS.loc[PER_RUN_RESULTS['run']==r, 'n_features'].iloc[0]} fitur, Acc GWO {PER_RUN_RESULTS.loc[PER_RUN_RESULTS['run']==r, 'gwo_acc'].iloc[0]:.2%}",
        )
        row = PER_RUN_RESULTS[PER_RUN_RESULTS["run"] == run_pick].iloc[0]
        feats_list = [f.strip().replace(" ", "_") if f.strip() != "band-like infiltrate" else "band-like_infiltrate" for f in row["selected_features"].split(",")]

        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Fitur Terpilih", f"{int(row['n_features'])} / 34", f"Reduksi {(1 - row['n_features']/34)*100:.1f}%")
        c2.metric("Komposisi Fitur", f"{int(row['klinis'])} Klinis · {int(row['histo'])} Histo", "0 Usia")
        c3.metric("Akurasi Uji GWO", f"{row['gwo_acc']:.2%}", f"vs Baseline {row['base_acc']:.2%}")

        st.dataframe(
            pd.DataFrame({
                "No": range(1, len(feats_list) + 1),
                "Nama Fitur": feats_list,
                "Deskripsi": [FEATURE_DESCRIPTIONS.get(f, "-") for f in feats_list],
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            PER_RUN_RESULTS[["run", "seed", "n_features", "gwo_acc", "selected_features"]],
            use_container_width=True,
            hide_index=True,
        )


def render_feature_and_error_analysis(
    df: pd.DataFrame,
    frekuensi_df: pd.DataFrame,
    output_dir: str,
) -> None:
    """Render Feature Selection Frequency, Biomarker Profile, Confusion Matrix, and Error Analysis."""
    st.markdown("### Analisis Fitur Terpilih, Evaluasi Klasifikasi & Error Analysis")

    tab_freq, tab_profile, tab_cm, tab_stat = st.tabs([
        "Frekuensi Fitur GWO",
        "Profil Penanda per Kelas",
        "Confusion Matrix & Error Analysis",
        "Uji Wilcoxon & Studi Terdahulu",
    ])

    with tab_freq:
        col_a, col_b = st.columns([1, 1])
        with col_a:
            min_freq = st.slider("Filter minimal frekuensi terpilih (dari 10 run)", 0, 10, 1)
        with col_b:
            grp_opts = st.multiselect(
                "Filter kelompok fitur",
                options=frekuensi_df["kelompok"].unique().tolist(),
                default=frekuensi_df["kelompok"].unique().tolist(),
            )

        filtered_freq = frekuensi_df[
            (frekuensi_df["dipilih_kali"] >= min_freq) & (frekuensi_df["kelompok"].isin(grp_opts))
        ]
        st.plotly_chart(plot_feature_frequency(filtered_freq), use_container_width=True)

        st.markdown(
            "**Temuan Utama:** `fibrosis_of_the_papillary_dermis` dan `koebner_phenomenon` terpilih **10/10 (100%)**, "
            "diikuti `disappearance_of_the_granular_layer` (**9/10**). "
            "Sebanyak **7 fitur konsensus** terpilih pada minimal 5 dari 10 run, sedangkan fitur `age` tidak pernah terpilih (`0/10`)."
        )

        with st.expander("Lihat Tabel Lengkap Frekuensi (`output/frekuensi_fitur.csv`) & Gambar Asli"):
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
        st.markdown(
            """
            **Interpretasi Klinis & Histopatologis Fitur Penanda (Tabel 4.4 Laporan):**
            - **`fibrosis_of_the_papillary_dermis`** (`mean 2,29`): Penanda khas **Chronic dermatitis (CD)** (hampir 0 di kelas lain).
            - **`perifollicular_parakeratosis`** (`mean 2,05`): Penanda khas **Pityriasis rubra pilaris (PRP)**.
            - **`band-like_infiltrate`** (`mean 2,72`): Penanda sangat kuat **Lichen planus (LP)**.
            - **`clubbing_of_the_rete_ridges`** (`2,12`), **`thinning_of_the_suprapapillary_epidermis`** (`2,05`), dan **`disappearance_of_the_granular_layer`** (`1,20`): Penanda utama **Psoriasis (Pso)**.
            - **`koebner_phenomenon`**: Bernilai 0 pada SD, CD, dan PRP, sehingga membantu memisahkan kelompok tersebut dari Pso, LP, dan PR.
            - **Seboreic dermatitis (SD)** tidak memiliki fitur penanda dominan pada subset ini, sejalan dengan F1-score terendahnya (~86,9%).
            """
        )

    with tab_cm:
        st.plotly_chart(plot_confusion_matrices(CM_BASELINE, CM_GWO, CM_LABELS), use_container_width=True)

        m_base = compute_cm_metrics(CM_BASELINE, CM_LABELS)
        m_gwo = compute_cm_metrics(CM_GWO, CM_LABELS)
        merged = pd.DataFrame({
            "Kelas": m_base["Kelas"],
            "Support": m_base["Support"],
            "Precision (Base)": m_base["Precision"],
            "Recall (Base)": m_base["Recall"],
            "F1 (Base)": m_base["F1-Score"],
            "Precision (GWO)": m_gwo["Precision"],
            "Recall (GWO)": m_gwo["Recall"],
            "F1 (GWO)": m_gwo["F1-Score"],
        })
        st.markdown("#### Metrik Precision, Recall, dan F1-Score Agregat 10 Run (740 Prediksi)")
        st.dataframe(
            merged.style.format({
                "Precision (Base)": "{:.1%}",
                "Recall (Base)": "{:.1%}",
                "F1 (Base)": "{:.1%}",
                "Precision (GWO)": "{:.1%}",
                "Recall (GWO)": "{:.1%}",
                "F1 (GWO)": "{:.1%}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            **Analisis Pola Kesalahan Utama (Total Kesalahan: Baseline 37/740 vs GWO 40/740):**
            1. **Pityriasis rosea ↔ Seboreic dermatitis:** 15 kesalahan pada GWO (10 PR→SD, 5 SD→PR; 37,5% total error GWO) vs 14 kesalahan pada Baseline. Keduanya tidak memiliki fitur penanda tunggal yang dominan.
            2. **Psoriasis → Seboreic dermatitis:** 7 kesalahan pada GWO (Baseline: 4). Keduanya dapat melibatkan kulit kepala (*scalp involvement*), fitur yang tidak terpilih GWO.
            3. **Lichen planus & Chronic dermatitis:** Hampir sempurna (masing-masing hanya 4 dan 2 kesalahan, identik pada kedua model).
            """
        )

        with st.expander("Lihat Gambar Confusion Matrix Asli (`output/confusion_*.png`)"):
            c_img1, c_img2 = st.columns(2)
            p_b = os.path.join(output_dir, "confusion_baseline.png")
            p_g = os.path.join(output_dir, "confusion_gwo.png")
            if os.path.exists(p_b):
                c_img1.image(p_b, use_container_width=True)
            if os.path.exists(p_g):
                c_img2.image(p_g, use_container_width=True)

    with tab_stat:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown("#### Uji Peringkat Bertanda Wilcoxon (α = 0,05)")
            w_df = pd.DataFrame([
                {"Parameter": "Statistik Uji (W)", "Nilai": f"{WILCOXON_RESULT['statistic']:.1f}"},
                {"Parameter": "p-value", "Nilai": f"{WILCOXON_RESULT['p_value']:.4f}"},
                {"Parameter": "Pasangan Efektif", "Nilai": f"{WILCOXON_RESULT['effective_pairs']} dari 10 run (3 run selisih = 0)"},
                {"Parameter": "Keputusan", "Nilai": "Gagal tolak H₀ (tidak ada perbedaan signifikan)"},
            ])
            st.dataframe(w_df, use_container_width=True, hide_index=True)
            st.info(WILCOXON_RESULT["conclusion"])
        with c2:
            st.markdown("#### Perbandingan dengan Penelitian Terdahulu (Tabel 4.6)")
            st.dataframe(PRIOR_STUDIES, use_container_width=True, hide_index=True)
            st.caption(
                "Binary GWO + Decision Tree menggunakan jumlah fitur rata-rata paling sedikit (7,8 fitur) "
                "dibandingkan penelitian pembanding (11–34 fitur), dengan akurasi kompetitif (94,59 ± 2,55%)."
            )
