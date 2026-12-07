"""Structured experiment results, metadata, and report tables from LAPORAN PSD.docx & output/."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

PROJECT_INFO = {
    "title": "Seleksi Fitur Menggunakan Grey Wolf Optimizer untuk Mereduksi Dimensi dan Mempertahankan Akurasi Klasifikasi Penyakit Eritemato-Skuamosa pada Dataset Dermatology",
    "short_title": "Binary GWO Feature Selection — Dermatology ESD",
    "authors": [
        {"nama": "Muhammad Aqil Ramadhan", "nim": "123450066", "peran": "Ketua Proyek, Data Scientist"},
        {"nama": "Fairuz Ary Syifa", "nim": "123450044", "peran": "Anggota, Data Analyst"},
    ],
    "program": "Program Studi Sains Data, Fakultas Sains, Institut Teknologi Sumatera",
    "year": 2026,
    "methodology": "CRISP-DM (6 Fase)",
    "dataset_source": "UCI Machine Learning Repository — Dermatology (Ilter & Güvenir, 1998, CC BY 4.0)",
}

GWO_CONFIG = {
    "N_RUNS": 10,
    "N_WOLVES": 20,
    "N_ITERS": 50,
    "ALPHA": 0.95,
    "CV_FOLDS": 5,
    "TEST_SIZE": 0.2,
    "SEED_RANGE": "42–51",
    "THRESHOLD": 0.5,
    "EMPTY_FITNESS": 2.0,
    "CLASSIFIER": "DecisionTreeClassifier (Gini, default) + SimpleImputer(median)",
}

WILCOXON_RESULT = {
    "statistic": 11.0,
    "p_value": 0.6875,
    "alpha": 0.05,
    "effective_pairs": 7,
    "zero_diff_runs": 3,
    "conclusion": "Tidak terdapat perbedaan akurasi yang signifikan secara statistik antara baseline (34 fitur) dan GWO (p = 0,6875 > 0,05).",
}

# Tabel 3.9 & Cell 69 (Hasil per run 1-10 dari notebook & laporan)
PER_RUN_RESULTS = pd.DataFrame([
    {
        "run": 1, "seed": 42, "n_features": 6, "klinis": 1, "histo": 5, "usia": 0,
        "best_fitness": 0.0283, "cv_acc": 0.9795, "base_acc": 0.932432, "gwo_acc": 0.918919,
        "seconds": 23.33,
        "selected_features": "koebner phenomenon, fibrosis of the papillary dermis, clubbing of the rete ridges, disappearance of the granular layer, vacuolisation and damage of basal layer, follicular horn plug",
    },
    {
        "run": 2, "seed": 43, "n_features": 9, "klinis": 4, "histo": 5, "usia": 0,
        "best_fitness": 0.0361, "cv_acc": 0.9759, "base_acc": 0.959459, "gwo_acc": 0.972973,
        "seconds": 18.89,
        "selected_features": "erythema, koebner phenomenon, follicular papules, scalp involvement, fibrosis of the papillary dermis, elongation of the rete ridges, thinning of the suprapapillary epidermis, disappearance of the granular layer, band-like infiltrate",
    },
    {
        "run": 3, "seed": 44, "n_features": 11, "klinis": 3, "histo": 8, "usia": 0,
        "best_fitness": 0.0357, "cv_acc": 0.9795, "base_acc": 0.932432, "gwo_acc": 0.905405,
        "seconds": 19.84,
        "selected_features": "itching, koebner phenomenon, knee and elbow involvement, eosinophils in the infiltrate, fibrosis of the papillary dermis, exocytosis, clubbing of the rete ridges, vacuolisation and damage of basal layer, spongiosis, perifollicular parakeratosis, band-like infiltrate",
    },
    {
        "run": 4, "seed": 45, "n_features": 9, "klinis": 1, "histo": 8, "usia": 0,
        "best_fitness": 0.0425, "cv_acc": 0.9692, "base_acc": 0.972973, "gwo_acc": 0.932432,
        "seconds": 18.05,
        "selected_features": "koebner phenomenon, melanin incontinence, fibrosis of the papillary dermis, acanthosis, hyperkeratosis, thinning of the suprapapillary epidermis, disappearance of the granular layer, spongiosis, perifollicular parakeratosis",
    },
    {
        "run": 5, "seed": 46, "n_features": 8, "klinis": 4, "histo": 4, "usia": 0,
        "best_fitness": 0.0379, "cv_acc": 0.9725, "base_acc": 0.959459, "gwo_acc": 0.972973,
        "seconds": 17.50,
        "selected_features": "koebner phenomenon, follicular papules, oral mucosal involvement, knee and elbow involvement, melanin incontinence, fibrosis of the papillary dermis, thinning of the suprapapillary epidermis, disappearance of the granular layer",
    },
    {
        "run": 6, "seed": 47, "n_features": 6, "klinis": 1, "histo": 5, "usia": 0,
        "best_fitness": 0.0381, "cv_acc": 0.9691, "base_acc": 0.932432, "gwo_acc": 0.959459,
        "seconds": 15.97,
        "selected_features": "koebner phenomenon, fibrosis of the papillary dermis, clubbing of the rete ridges, disappearance of the granular layer, perifollicular parakeratosis, band-like infiltrate",
    },
    {
        "run": 7, "seed": 48, "n_features": 7, "klinis": 1, "histo": 6, "usia": 0,
        "best_fitness": 0.0265, "cv_acc": 0.9829, "base_acc": 0.945946, "gwo_acc": 0.945946,
        "seconds": 17.77,
        "selected_features": "koebner phenomenon, fibrosis of the papillary dermis, clubbing of the rete ridges, thinning of the suprapapillary epidermis, disappearance of the granular layer, perifollicular parakeratosis, band-like infiltrate",
    },
    {
        "run": 8, "seed": 49, "n_features": 6, "klinis": 2, "histo": 4, "usia": 0,
        "best_fitness": 0.0186, "cv_acc": 0.9897, "base_acc": 0.918919, "gwo_acc": 0.918919,
        "seconds": 13.60,
        "selected_features": "koebner phenomenon, follicular papules, fibrosis of the papillary dermis, thinning of the suprapapillary epidermis, disappearance of the granular layer, band-like infiltrate",
    },
    {
        "run": 9, "seed": 50, "n_features": 10, "klinis": 2, "histo": 8, "usia": 0,
        "best_fitness": 0.0375, "cv_acc": 0.9760, "base_acc": 0.972973, "gwo_acc": 0.959459,
        "seconds": 19.79,
        "selected_features": "itching, koebner phenomenon, eosinophils in the infiltrate, fibrosis of the papillary dermis, acanthosis, hyperkeratosis, clubbing of the rete ridges, disappearance of the granular layer, vacuolisation and damage of basal layer, perifollicular parakeratosis",
    },
    {
        "run": 10, "seed": 51, "n_features": 6, "klinis": 1, "histo": 5, "usia": 0,
        "best_fitness": 0.0315, "cv_acc": 0.9761, "base_acc": 0.972973, "gwo_acc": 0.972973,
        "seconds": 15.54,
        "selected_features": "koebner phenomenon, fibrosis of the papillary dermis, thinning of the suprapapillary epidermis, disappearance of the granular layer, perifollicular parakeratosis, band-like infiltrate",
    },
])
PER_RUN_RESULTS["selisih"] = PER_RUN_RESULTS["gwo_acc"] - PER_RUN_RESULTS["base_acc"]

# Tabel B.3: Rata-rata fitness terbaik GWO per iterasi terpilih (10 run)
CONVERGENCE_MILESTONES = pd.DataFrame([
    {"iterasi": 1, "mean_fitness": 0.0663, "std_fitness": 0.0117, "min_fitness": 0.0463},
    {"iterasi": 5, "mean_fitness": 0.0500, "std_fitness": 0.0088, "min_fitness": 0.0325},
    {"iterasi": 10, "mean_fitness": 0.0402, "std_fitness": 0.0069, "min_fitness": 0.0281},
    {"iterasi": 15, "mean_fitness": 0.0372, "std_fitness": 0.0081, "min_fitness": 0.0186},
    {"iterasi": 20, "mean_fitness": 0.0351, "std_fitness": 0.0076, "min_fitness": 0.0186},
    {"iterasi": 30, "mean_fitness": 0.0336, "std_fitness": 0.0072, "min_fitness": 0.0186},
    {"iterasi": 34, "mean_fitness": 0.0333, "std_fitness": 0.0067, "min_fitness": 0.0186},
    {"iterasi": 50, "mean_fitness": 0.0333, "std_fitness": 0.0067, "min_fitness": 0.0186},
])

# Aggregate 10-run confusion matrices (740 predictions) matching output/confusion_*.png
CM_LABELS = [
    "Psoriasis",
    "Seboreic dermatitis",
    "Lichen planus",
    "Pityriasis rosea",
    "Chronic dermatitis",
    "Pityriasis rubra pilaris",
]

CM_BASELINE = np.array([
    [225, 4, 0, 1, 0, 0],
    [3, 105, 1, 7, 0, 4],
    [0, 0, 146, 2, 2, 0],
    [0, 7, 0, 93, 0, 0],
    [2, 0, 0, 0, 98, 0],
    [0, 4, 0, 0, 0, 36],
], dtype=int)

CM_GWO = np.array([
    [223, 7, 0, 0, 0, 0],
    [3, 106, 1, 5, 0, 5],
    [0, 0, 146, 2, 2, 0],
    [0, 10, 0, 90, 0, 0],
    [2, 0, 0, 0, 98, 0],
    [0, 1, 0, 0, 2, 37],
], dtype=int)

# Tabel 4.3: Pencapaian sasaran dan kriteria keberhasilan teknis
SUCCESS_CRITERIA = pd.DataFrame([
    {
        "Kriteria": "Reduksi jumlah fitur",
        "Target": "≤ 17 fitur (reduksi ≥ 50%)",
        "Hasil": "7,8 fitur rata-rata (output CSV: 7,9), maks. 11 (reduksi 77,1%)",
        "Status": "Tercapai",
    },
    {
        "Kriteria": "Akurasi data uji",
        "Target": "≥ 90%",
        "Hasil": "94,59% rata-rata (min. 90,54%, maks. 97,30%)",
        "Status": "Tercapai",
    },
    {
        "Kriteria": "Selisih terhadap baseline",
        "Target": "≤ 5 poin persentase",
        "Hasil": "0,41 poin rata-rata (maks. 4,05 poin); p = 0,6875 (tidak signifikan)",
        "Status": "Tercapai",
    },
    {
        "Kriteria": "Stabilitas 10 run",
        "Target": "Dilaporkan rata-rata dan simpangan baku",
        "Hasil": "Dilaporkan lengkap untuk 10 run (seed 42–51)",
        "Status": "Tercapai",
    },
    {
        "Kriteria": "Reproduktifitas",
        "Target": "Seed dan versi library tercatat",
        "Hasil": "Seed tercatat (42–51); versi library belum dicatat di notebook awal",
        "Status": "Sebagian",
    },
])

# Tabel 4.5: Cost-Benefit / Efficiency Analysis
EFFICIENCY_TABLE = pd.DataFrame([
    {"Aspek": "Jumlah fitur dicatat per pasien", "Tanpa Seleksi": "34 fitur", "Dengan GWO": "6–11 fitur (rata-rata 7,8–7,9)", "Keterangan": "Pengurangan ±77,1%"},
    {"Aspek": "Pengamatan histopatologi", "Tanpa Seleksi": "22 fitur", "Dengan GWO": "5,8 fitur (rata-rata)", "Keterangan": "Biopsi tetap diperlukan, pengamatan mikroskop jauh lebih ringkas"},
    {"Aspek": "Pengamatan klinis (tanpa usia)", "Tanpa Seleksi": "11 fitur", "Dengan GWO": "2,0 fitur (rata-rata)", "Keterangan": "Pengurangan 81,8%"},
    {"Aspek": "Akurasi data uji (10 run)", "Tanpa Seleksi": "95,00% ± 2,02%", "Dengan GWO": "94,59% ± 2,55%", "Keterangan": "Tidak berbeda signifikan (Wilcoxon p = 0,6875)"},
    {"Aspek": "Waktu seleksi fitur", "Tanpa Seleksi": "–", "Dengan GWO": "±18 detik / run (±3 menit total)", "Keterangan": "Hanya satu kali saat pelatihan"},
    {"Aspek": "Biaya proyek", "Tanpa Seleksi": "–", "Dengan GWO": "Rp0", "Keterangan": "Dataset publik UCI (CC BY 4.0) & perangkat lunak sumber terbuka"},
])

# Tabel 4.6: Perbandingan dengan penelitian terdahulu
PRIOR_STUDIES = pd.DataFrame([
    {"Penelitian": "Güvenir dkk. (dalam [3])", "Metode": "VFI5", "Jumlah Fitur": "34", "Akurasi": "96,20%", "Skema Evaluasi": "Tidak dirinci"},
    {"Penelitian": "Menai & Altayash (dalam [3])", "Metode": "Boosting Decision Tree (unpruned)", "Jumlah Fitur": "34", "Akurasi": "96,72%", "Skema Evaluasi": "Tidak dirinci"},
    {"Penelitian": "Maghooli dkk. (2016) [3]", "Metode": "CART", "Jumlah Fitur": "34", "Akurasi": "94,84%", "Skema Evaluasi": "CRISP-DM, Clementine 12.0"},
    {"Penelitian": "Xie dkk. (2013) [8]", "Metode": "Seleksi fitur hibrida 2 tahap + SVM", "Jumlah Fitur": "11", "Akurasi": "100,00%", "Skema Evaluasi": "10-fold CV (fold terbaik)"},
    {"Penelitian": "Balbal (2025) [9]", "Metode": "Wrapper feature selection + Naive Bayes", "Jumlah Fitur": "18", "Akurasi": "99,45%", "Skema Evaluasi": "Tidak dirinci"},
    {"Penelitian": "Proyek ini (Baseline)", "Metode": "Decision Tree (Gini)", "Jumlah Fitur": "34", "Akurasi": "95,00 ± 2,02%", "Skema Evaluasi": "10 × hold-out 80:20 berpasangan"},
    {"Penelitian": "Proyek ini (GWO)", "Metode": "Binary GWO + Decision Tree", "Jumlah Fitur": "7,8 (6–11)", "Akurasi": "94,59 ± 2,55%", "Skema Evaluasi": "10 × hold-out 80:20 berpasangan"},
])

# Deskripsi ringkas fitur dermatology untuk tooltip/tabel
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "erythema": "Kemerahan pada kulit (0–3)",
    "scaling": "Sisik pada permukaan kulit (0–3)",
    "definite_borders": "Batas lesi yang tegas (0–3)",
    "itching": "Rasa gatal (0–3)",
    "koebner_phenomenon": "Munculnya lesi baru di area trauma/garukan (0–3)",
    "polygonal_papules": "Papula berbentuk poligonal (0–3)",
    "follicular_papules": "Papula pada folikel rambut (0–3)",
    "oral_mucosal_involvement": "Keterlibatan mukosa mulut (0–3)",
    "knee_and_elbow_involvement": "Keterlibatan area lutut & siku (0–3)",
    "scalp_involvement": "Keterlibatan kulit kepala (0–3)",
    "family_history": "Riwayat keluarga penyakit serupa (0/1)",
    "melanin_incontinence": "Inkontinensia melanin di dermis (0–3)",
    "eosinophils_in_the_infiltrate": "Eosinofil pada infiltrat seluler (0–2)",
    "pnl_infiltrate": "Infiltrat leukosit polimorfonuklear (0–3)",
    "fibrosis_of_the_papillary_dermis": "Fibrosis pada dermis papilaris (0–3)",
    "exocytosis": "Eksositosis sel radang ke epidermis (0–3)",
    "acanthosis": "Penebalan lapisan stratum spinosum (0–3)",
    "hyperkeratosis": "Penebalan stratum korneum (0–3)",
    "parakeratosis": "Retensi inti sel pada stratum korneum (0–3)",
    "clubbing_of_the_rete_ridges": "Pembesaran ujung rete ridges (0–3)",
    "elongation_of_the_rete_ridges": "Pemanjangan rete ridges (0–3)",
    "thinning_of_the_suprapapillary_epidermis": "Penipisan epidermis suprapapilaris (0–3)",
    "spongiform_pustule": "Pustula spongiformis Kogoj (0–3)",
    "munro_microabcess": "Mikroabses Munro (0–3)",
    "focal_hypergranulosis": "Hipergranulosis fokal (0–3)",
    "disappearance_of_the_granular_layer": "Hilangnya lapisan granular (0–3)",
    "vacuolisation_and_damage_of_basal_layer": "Vakuolisasi & kerusakan lapisan basal (0–3)",
    "spongiosis": "Edema interseluler epidermis (0–3)",
    "saw-tooth_appearance_of_retes": "Bentuk gigi gergaji pada rete ridges (0–3)",
    "follicular_horn_plug": "Sumbatan tanduk folikuler (0–3)",
    "perifollicular_parakeratosis": "Parakeratosis perifolikuler (0–3)",
    "inflammatory_monoluclear_inflitrate": "Infiltrat sel radang mononuklear (0–3)",
    "band-like_infiltrate": "Infiltrat limfositik berbentuk pita (0–3)",
    "age": "Usia pasien dalam tahun (0–75)",
}


def compute_cm_metrics(cm: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Compute per-class Precision, Recall, F1-score, and Support from a confusion matrix."""
    rows = []
    total = cm.sum()
    correct = np.trace(cm)
    for i, label in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "Kelas": label,
            "Support": support,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
        })
    df_m = pd.DataFrame(rows)
    macro_row = {
        "Kelas": "Macro Average",
        "Support": int(total),
        "Precision": df_m["Precision"].mean(),
        "Recall": df_m["Recall"].mean(),
        "F1-Score": df_m["F1-Score"].mean(),
    }
    acc_row = {
        "Kelas": "Overall Accuracy",
        "Support": int(total),
        "Precision": correct / total if total else 0.0,
        "Recall": correct / total if total else 0.0,
        "F1-Score": correct / total if total else 0.0,
    }
    return pd.concat([df_m, pd.DataFrame([macro_row, acc_row])], ignore_index=True)


def load_saved_outputs(output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ringkasan.csv and frekuensi_fitur.csv from output/."""
    ringkasan_path = os.path.join(output_dir, "ringkasan.csv")
    freq_path = os.path.join(output_dir, "frekuensi_fitur.csv")
    ringkasan = pd.read_csv(ringkasan_path)
    frekuensi = pd.read_csv(freq_path)
    return ringkasan, frekuensi
