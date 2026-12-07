"""Interactive views: Live Binary GWO Simulation and Decision Tree Prediction Prototype."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

from src.charts import plot_confusion_matrices, plot_single_live_curve
from src.gwo_core import (
    CLASS_NAMES,
    create_model,
    get_feature_groups,
    run_single_simulation,
)
from src.report_data import CM_LABELS, FEATURE_DESCRIPTIONS


CONSENSUS_7_FEATURES = [
    "koebner_phenomenon",
    "fibrosis_of_the_papillary_dermis",
    "disappearance_of_the_granular_layer",
    "perifollicular_parakeratosis",
    "band-like_infiltrate",
    "thinning_of_the_suprapapillary_epidermis",
    "clubbing_of_the_rete_ridges",
]

RUN10_6_FEATURES = [
    "koebner_phenomenon",
    "fibrosis_of_the_papillary_dermis",
    "thinning_of_the_suprapapillary_epidermis",
    "disappearance_of_the_granular_layer",
    "perifollicular_parakeratosis",
    "band-like_infiltrate",
]


@st.cache_resource
def _train_prototype_model(
    df_json: str,
    subset_tuple: tuple[str, ...],
    seed: int = 51,
):
    """Train Decision Tree pipeline on 80% stratified split and return model + test set."""
    df = pd.read_json(StringIO(df_json), orient="split")
    X = df[list(subset_tuple)]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    model = create_model(seed=seed)
    model.fit(X_train.to_numpy(dtype=float), y_train.to_numpy())
    test_acc = float(model.score(X_test.to_numpy(dtype=float), y_test.to_numpy()))
    return model, X_test, y_test, test_acc


def render_live_simulation(df: pd.DataFrame, features: list[str]) -> None:
    """Render interactive single-run Binary GWO simulation."""
    st.markdown("### Simulasi Live: Binary GWO + Decision Tree")
    st.caption(
        "Uji langsung algoritma Binary GWO dari notebook pada `output/dermatology.csv` "
        "dengan parameter yang dapat diatur. Satu run penuh (20 serigala, 50 iterasi) membutuhkan ±10–25 detik."
    )

    with st.form("gwo_sim_form"):
        c1, c2, c3 = st.columns(3)
        n_wolves = c1.slider("Jumlah Serigala (N_WOLVES)", min_value=6, max_value=30, value=20, step=2)
        n_iters = c2.slider("Jumlah Iterasi (N_ITERS)", min_value=10, max_value=60, value=40, step=5)
        alpha = c3.slider("Bobot Akurasi Fitness (α)", min_value=0.70, max_value=0.99, value=0.95, step=0.01)

        c4, c5, c6 = st.columns(3)
        cv_folds = c4.selectbox("Stratified CV Folds", options=[3, 5], index=1)
        test_size = c5.select_slider("Proporsi Data Uji", options=[0.15, 0.20, 0.25, 0.30], value=0.20)
        seed = c6.number_input("Random Seed", min_value=0, max_value=9999, value=51, step=1)

        submitted = st.form_submit_button("Jalankan Simulasi Binary GWO", type="primary")

    if submitted:
        progress_bar = st.progress(0, text="Menginisialisasi populasi serigala...")
        status_text = st.empty()

        def on_iter(step: int, total: int, best_fit: float) -> None:
            pct = int(step / total * 100)
            progress_bar.progress(pct, text=f"Iterasi {step}/{total} — Best Fitness: {best_fit:.4f}")
            status_text.caption(f"Evaluasi iterasi {step} dari {total}...")

        X = df[features].copy()
        y = df["class"].copy()
        res = run_single_simulation(
            X, y, features,
            n_wolves=int(n_wolves),
            n_iters=int(n_iters),
            alpha=float(alpha),
            cv_folds=int(cv_folds),
            test_size=float(test_size),
            seed=int(seed),
            on_iter=on_iter,
        )
        progress_bar.empty()
        status_text.empty()
        st.session_state["live_sim_result"] = res

    res = st.session_state.get("live_sim_result")
    if res is not None:
        m1, m2, m3, m4 = st.columns(4)
        diff_acc = (res["gwo_acc"] - res["base_acc"]) * 100
        m1.metric("Akurasi Baseline (34 fitur)", f"{res['base_acc']:.2%}", f"Macro-F1: {res['base_macro_f1']:.2%}")
        m2.metric("Akurasi GWO", f"{res['gwo_acc']:.2%}", f"{diff_acc:+.2f} poin vs baseline")
        m3.metric("Fitur Terpilih", f"{res['n_selected']} / {len(features)}", f"Reduksi {res['reduction_pct']:.1f}%")
        m4.metric("Waktu & Fitness", f"{res['elapsed_sec']} dtk", f"Fitness: {res['best_fitness']:.4f}")

        col_l, col_r = st.columns([1.15, 1])
        with col_l:
            st.plotly_chart(plot_single_live_curve(res["curve"]), use_container_width=True)
        with col_r:
            st.markdown("#### Fitur Terpilih pada Simulasi")
            sel_df = pd.DataFrame({
                "No": range(1, res["n_selected"] + 1),
                "Fitur": res["selected_features"],
                "Kelompok": res["selected_groups"],
                "Deskripsi": [FEATURE_DESCRIPTIONS.get(f, "-") for f in res["selected_features"]],
            })
            st.dataframe(sel_df, use_container_width=True, hide_index=True, height=300)

        st.plotly_chart(
            plot_confusion_matrices(res["cm_baseline"], res["cm_gwo"], CM_LABELS),
            use_container_width=True,
        )


def render_prediction_prototype(df: pd.DataFrame, features: list[str]) -> None:
    """Render interactive Decision Tree prediction prototype with explainable rules."""
    st.markdown("### Prototype Klasifikasi Penyakit Eritemato-Skuamosa (ESD)")
    st.warning(
        "**Disclaimer Medis (Laporan Subbab 1.6.2 & Lampiran C):** Prototype ini dibuat untuk keperluan "
        "penelitian dan edukasi sains data. Hasil prediksi **bukan** diagnosis medis dan tidak menggantikan "
        "penilaian dokter spesialis kulit."
    )

    subset_choice = st.radio(
        "Pilih Subset Fitur Model Decision Tree:",
        options=[
            "Konsensus GWO ≥ 5/10 (7 Fitur)",
            "Subset Run 10 / Seed 51 (6 Fitur — Reduksi 82,35%)",
            "Baseline Lengkap (34 Fitur)",
        ],
        horizontal=True,
    )

    if subset_choice.startswith("Konsensus"):
        active_features = CONSENSUS_7_FEATURES
    elif subset_choice.startswith("Subset Run 10"):
        active_features = RUN10_6_FEATURES
    else:
        active_features = features

    df_json = df.to_json(orient="split")
    model, X_test, y_test, test_acc = _train_prototype_model(df_json, tuple(active_features), seed=51)

    c_top1, c_top2, c_top3 = st.columns(3)
    c_top1.metric("Jumlah Fitur Input", f"{len(active_features)} fitur")
    c_top2.metric("Akurasi Data Uji (Seed 51, n=74)", f"{test_acc:.2%}")
    c_top3.metric("Klasifikator", "Decision Tree (Gini)")

    input_mode = st.radio(
        "Sumber Nilai Input:",
        options=["Muat Sampel Uji Nyata (dari 74 data uji)", "Input Manual Fitur"],
        horizontal=True,
    )

    input_values: dict[str, float] = {}
    actual_class: int | None = None

    if input_mode.startswith("Muat"):
        test_indices = X_test.index.tolist()
        picked_idx = st.selectbox(
            "Pilih Indeks Pasien dari Data Uji (Unseen Test Set):",
            options=test_indices,
            format_func=lambda idx: f"Pasien #{idx} — Kelas Aktual: {CLASS_NAMES[int(y_test.loc[idx])]}",
        )
        sample_row = X_test.loc[picked_idx]
        actual_class = int(y_test.loc[picked_idx])
        for feat in active_features:
            val = sample_row[feat]
            input_values[feat] = float(val) if pd.notna(val) else np.nan
        st.dataframe(
            pd.DataFrame([
                {
                    "Fitur": f,
                    "Nilai": "-" if pd.isna(input_values[f]) else f"{input_values[f]:.0f}",
                    "Keterangan": FEATURE_DESCRIPTIONS.get(f, "-"),
                }
                for f in active_features
            ]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.markdown("#### Masukkan Nilai Pengamatan Klinis & Histopatologi")
        cols = st.columns(2)
        for idx, feat in enumerate(active_features):
            col = cols[idx % 2]
            desc = FEATURE_DESCRIPTIONS.get(feat, "")
            if feat == "age":
                input_values[feat] = float(col.slider(f"{feat} ({desc})", 0, 75, 35))
            elif feat == "family_history":
                input_values[feat] = float(col.selectbox(f"{feat} ({desc})", [0, 1], index=0))
            elif feat == "eosinophils_in_the_infiltrate":
                input_values[feat] = float(col.slider(f"{feat} ({desc})", 0, 2, 0))
            else:
                input_values[feat] = float(col.slider(f"{feat} ({desc})", 0, 3, 0))

    X_input = np.array([[input_values[f] for f in active_features]], dtype=float)
    pred_class = int(model.predict(X_input)[0])
    probs = model.predict_proba(X_input)[0]
    classes = model.classes_

    st.divider()
    r1, r2 = st.columns([1, 1.3])
    with r1:
        st.markdown("#### Hasil Prediksi")
        st.success(f"**Prediksi Penyakit:** {pred_class}. {CLASS_NAMES[pred_class]}")
        if actual_class is not None:
            if actual_class == pred_class:
                st.info(f"**Label Aktual:** {actual_class}. {CLASS_NAMES[actual_class]} (Prediksi Tepat)")
            else:
                st.error(f"**Label Aktual:** {actual_class}. {CLASS_NAMES[actual_class]} (Misklasifikasi)")
    with r2:
        prob_df = pd.DataFrame({
            "Penyakit": [f"{int(c)}. {CLASS_NAMES[int(c)]}" for c in classes],
            "Probabilitas": probs,
        })
        st.markdown("#### Distribusi Probabilitas Daun Decision Tree")
        st.dataframe(
            prob_df.style.format({"Probabilitas": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Lihat Aturan Pohon Keputusan (Decision Tree Rules)"):
        clf = model.named_steps["classifier"]
        rules = export_text(clf, feature_names=active_features, max_depth=6)
        st.code(rules, language="text")
        groups = get_feature_groups(features)
        st.caption(f"Total fitur dalam dataset: {len(features)} ({groups.count('Klinis')} Klinis, {groups.count('Histopatologi')} Histopatologi, {groups.count('Usia')} Usia).")
