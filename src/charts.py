"""Reusable Plotly chart builders with consistent visual styling for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASELINE_COLOR = "#3B82F6"
GWO_COLOR = "#EA580C"
CLINICAL_COLOR = "#2563EB"
HISTO_COLOR = "#EA580C"
AGE_COLOR = "#10B981"

GROUP_COLORS = {
    "Klinis": CLINICAL_COLOR,
    "Histopatologi": HISTO_COLOR,
    "Usia": AGE_COLOR,
    "Lainnya": "#64748B",
}


def _apply_base_layout(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, font=dict(size=16)) if title else None,
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 24, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig


def plot_class_distribution(df: pd.DataFrame, class_names: dict[int, str]) -> go.Figure:
    counts = df["class"].value_counts().sort_index()
    labels = [f"{k}. {class_names[k]}" for k in counts.index]
    pcts = (counts.values / len(df) * 100).round(1)

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts.values,
            text=[f"{v} ({p}%)" for v, p in zip(counts.values, pcts)],
            textposition="outside",
            marker_color=["#2563EB", "#3B82F6", "#0EA5E9", "#14B8A6", "#F59E0B", "#EF4444"],
            hovertemplate="<b>%{x}</b><br>Jumlah: %{y} pasien<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Jumlah Sampel", range=[0, counts.max() * 1.18])
    fig.update_xaxes(title_text="Kelas Penyakit")
    return _apply_base_layout(fig, height=390, title="Distribusi 6 Kelas Penyakit Erythemato-Squamous")


def plot_age_distribution(df: pd.DataFrame, class_names: dict[int, str]) -> go.Figure:
    sub = df.dropna(subset=["age"]).copy()
    sub["Penyakit"] = sub["class"].map(class_names)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Histogram Usia Keseluruhan (n=358)", "Sebaran Usia per Kelas Penyakit"),
        horizontal_spacing=0.1,
    )
    fig.add_trace(
        go.Histogram(
            x=sub["age"], nbinsx=20, marker_color="#0EA5E9", opacity=0.85,
            name="Usia", showlegend=False,
        ),
        row=1, col=1,
    )
    for k, name in class_names.items():
        vals = sub.loc[sub["class"] == k, "age"]
        fig.add_trace(
            go.Box(y=vals, name=name, boxmean=True, showlegend=False),
            row=1, col=2,
        )
    fig.update_xaxes(title_text="Usia (tahun)", row=1, col=1)
    fig.update_yaxes(title_text="Frekuensi", row=1, col=1)
    fig.update_yaxes(title_text="Usia (tahun)", row=1, col=2)
    return _apply_base_layout(fig, height=400)


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorscale="RdBu_r",
            zmid=0,
            zmin=-1,
            zmax=1,
            hovertemplate="Fitur X: %{x}<br>Fitur Y: %{y}<br>Pearson r: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Heatmap Korelasi Pearson Antar 34 Fitur", x=0.0, font=dict(size=16)),
        height=680,
        margin=dict(l=20, r=20, t=48, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(tickfont=dict(size=9), tickangle=45)
    fig.update_yaxes(tickfont=dict(size=9), autorange="reversed")
    return fig


def plot_convergence_milestones(conv_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    upper = conv_df["mean_fitness"] + conv_df["std_fitness"]
    lower = conv_df["mean_fitness"] - conv_df["std_fitness"]

    fig.add_trace(
        go.Scatter(
            x=pd.concat([conv_df["iterasi"], conv_df["iterasi"][::-1]]),
            y=pd.concat([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(234, 88, 12, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="±1 Simpangan Baku",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=conv_df["iterasi"],
            y=conv_df["mean_fitness"],
            mode="lines+markers",
            line=dict(color=GWO_COLOR, width=3),
            marker=dict(size=7),
            name="Rata-rata Fitness Terbaik",
            hovertemplate="Iterasi %{x}<br>Rata-rata Fitness: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=conv_df["iterasi"],
            y=conv_df["min_fitness"],
            mode="lines+markers",
            line=dict(color="#10B981", width=2, dash="dash"),
            marker=dict(size=6),
            name="Minimum Fitness (Run Terbaik)",
            hovertemplate="Iterasi %{x}<br>Min Fitness: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Iterasi GWO", dtick=5)
    fig.update_yaxes(title_text="Nilai Fitness (lebih kecil lebih baik)")
    return _apply_base_layout(fig, height=400, title="Kurva Konvergensi Fitness Terbaik GWO (10 Run)")


def plot_per_run_comparison(runs_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Akurasi Uji per Run: Baseline vs GWO", "Jumlah Fitur Terpilih GWO per Run"),
        horizontal_spacing=0.1,
    )

    fig.add_trace(
        go.Scatter(
            x=runs_df["run"], y=runs_df["base_acc"] * 100,
            mode="lines+markers", name="Baseline (34 fitur)",
            line=dict(color=BASELINE_COLOR, width=2.5), marker=dict(size=8),
            hovertemplate="Run %{x}<br>Baseline: %{y:.2f}%<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=runs_df["run"], y=runs_df["gwo_acc"] * 100,
            mode="lines+markers", name="GWO (Fitur Terpilih)",
            line=dict(color=GWO_COLOR, width=2.5), marker=dict(size=8, symbol="diamond"),
            hovertemplate="Run %{x}<br>GWO: %{y:.2f}%<extra></extra>",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=runs_df["run"], y=runs_df["klinis"], name="Klinis",
            marker_color=CLINICAL_COLOR,
            hovertemplate="Run %{x}<br>Klinis: %{y}<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Bar(
            x=runs_df["run"], y=runs_df["histo"], name="Histopatologi",
            marker_color=HISTO_COLOR,
            hovertemplate="Run %{x}<br>Histopatologi: %{y}<extra></extra>",
        ),
        row=1, col=2,
    )

    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Run ke-", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Run ke-", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Akurasi (%)", range=[88, 100], row=1, col=1)
    fig.update_yaxes(title_text="Jumlah Fitur Terpilih", range=[0, 14], row=1, col=2)
    return _apply_base_layout(fig, height=410)


def plot_feature_frequency(freq_df: pd.DataFrame) -> go.Figure:
    ordered = freq_df.sort_values(["dipilih_kali", "fitur"], ascending=[True, True])
    colors = [GROUP_COLORS.get(g, "#64748B") for g in ordered["kelompok"]]

    fig = go.Figure(
        go.Bar(
            x=ordered["dipilih_kali"],
            y=ordered["fitur"],
            orientation="h",
            marker_color=colors,
            text=[f"{int(c)}/10 ({p:.0f}%)" for c, p in zip(ordered["dipilih_kali"], ordered["persen"])],
            textposition="outside",
            customdata=ordered["kelompok"],
            hovertemplate="<b>%{y}</b><br>Kelompok: %{customdata}<br>Terpilih: %{x}/10 run<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Frekuensi Terpilih (dari 10 Run)", range=[0, 11.8], dtick=2)
    fig.update_yaxes(title_text="")
    height = max(360, 24 * len(ordered) + 90)
    return _apply_base_layout(fig, height=height, title="Frekuensi Pemilihan Fitur oleh Binary GWO")


def plot_class_feature_profile(df: pd.DataFrame, features_to_show: list[str], class_short: dict[int, str]) -> go.Figure:
    means = df.groupby("class")[features_to_show].mean().T
    means.columns = [class_short[c] for c in means.columns]

    fig = go.Figure(
        go.Heatmap(
            z=means.values,
            x=means.columns,
            y=means.index,
            colorscale="YlOrRd",
            text=np.round(means.values, 2),
            texttemplate="%{text:.2f}",
            hovertemplate="Fitur: %{y}<br>Kelas: %{x}<br>Rata-rata: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_base_layout(fig, height=390, title="Rata-rata Nilai Fitur Penanda per Kelas Penyakit (Skala 0–3)")


def plot_confusion_matrices(cm_base: np.ndarray, cm_gwo: np.ndarray, labels: list[str]) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Baseline (34 Fitur) — Agregat 10 Run", "GWO (Fitur Terpilih) — Agregat 10 Run"),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Heatmap(
            z=cm_base, x=labels, y=labels,
            colorscale="Blues", showscale=False,
            text=cm_base, texttemplate="%{text}",
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=cm_gwo, x=labels, y=labels,
            colorscale="Oranges", showscale=False,
            text=cm_gwo, texttemplate="%{text}",
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.update_yaxes(autorange="reversed", title_text="Label Aktual", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    fig.update_xaxes(title_text="Prediksi", tickangle=30, row=1, col=1)
    fig.update_xaxes(title_text="Prediksi", tickangle=30, row=1, col=2)
    fig.update_layout(
        height=490,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_single_live_curve(curve: np.ndarray) -> go.Figure:
    iters = np.arange(1, len(curve) + 1)
    fig = go.Figure(
        go.Scatter(
            x=iters, y=curve,
            mode="lines+markers",
            line=dict(color=GWO_COLOR, width=2.5),
            marker=dict(size=5),
            hovertemplate="Iterasi %{x}<br>Best Fitness: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Iterasi")
    fig.update_yaxes(title_text="Best Fitness")
    return _apply_base_layout(fig, height=340, title="Kurva Konvergensi Simulasi GWO Live")
