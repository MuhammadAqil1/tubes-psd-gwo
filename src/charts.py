"""Reusable Plotly chart builders with vibrant, collision-free visual styling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASELINE_COLOR = "#4F46E5"  # Indigo
GWO_COLOR = "#F97316"       # Vibrant Coral-Orange
CLINICAL_COLOR = "#0EA5E9"  # Sky Blue
HISTO_COLOR = "#EC4899"     # Pink/Magenta
AGE_COLOR = "#10B981"       # Emerald

CLASS_PALETTE = [
    "#4F46E5",  # Indigo
    "#0EA5E9",  # Sky
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#F97316",  # Orange
    "#EC4899",  # Pink
]

GROUP_COLORS = {
    "Klinis": CLINICAL_COLOR,
    "Histopatologi": HISTO_COLOR,
    "Usia": AGE_COLOR,
    "Lainnya": "#64748B",
}


def _apply_base_layout(
    fig: go.Figure,
    height: int = 400,
    title: str | None = None,
    has_legend: bool = False,
) -> go.Figure:
    bottom_margin = 74 if has_legend else 32
    top_margin = 56 if title else 42
    fig.update_layout(
        title=dict(
            text=title,
            x=0.0,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(size=15, color="#0F172A"),
        )
        if title
        else None,
        height=height,
        margin=dict(l=24, r=28, t=top_margin, b=bottom_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248, 250, 252, 0.7)",
        font=dict(size=12, color="#1E293B"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.6)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.22)", zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.22)", zeroline=False, automargin=True)
    return fig


def plot_overview_metrics() -> go.Figure:
    """Compare Baseline vs GWO across Accuracy, Macro-F1, and Weighted-F1."""
    metrics = ["Akurasi", "Macro-F1", "Weighted-F1"]
    base_vals = [95.00, 93.68, 94.94]
    gwo_vals = [94.59, 93.42, 94.57]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline (34 Fitur)",
            x=metrics,
            y=base_vals,
            text=[f"{v:.2f}%" for v in base_vals],
            textposition="outside",
            marker_color=BASELINE_COLOR,
            hovertemplate="<b>%{x}</b><br>Baseline: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Binary GWO (7,8 Fitur)",
            x=metrics,
            y=gwo_vals,
            text=[f"{v:.2f}%" for v in gwo_vals],
            textposition="outside",
            marker_color=GWO_COLOR,
            hovertemplate="<b>%{x}</b><br>GWO: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Skor (%)", range=[85, 100.8])
    return _apply_base_layout(fig, height=370, title="Performa Klasifikasi: Baseline vs Binary GWO", has_legend=True)


def plot_feature_reduction_donut() -> go.Figure:
    """Donut chart visualizing 77.1% feature reduction from 34 features without label clipping."""
    labels = ["Histopatologi (5,8)", "Klinis (2,0)", "Direduksi (26,2)"]
    values = [5.8, 2.0, 26.2]
    colors = [HISTO_COLOR, CLINICAL_COLOR, "#CBD5E1"]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.58,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            hovertemplate="<b>%{label}</b><br>Proporsi: %{percent}<extra></extra>",
        )
    )
    fig.add_annotation(
        text="<b>77,1%</b><br>Reduksi",
        x=0.5,
        y=0.5,
        font=dict(size=17, color="#4F46E5"),
        showarrow=False,
    )
    fig = _apply_base_layout(fig, height=370, title="Efisiensi Dimensi (34 → 7,8 Fitur)", has_legend=True)
    fig.update_layout(showlegend=True, legend=dict(y=-0.14))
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
            marker=dict(color=CLASS_PALETTE, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="<b>%{x}</b><br>Jumlah: %{y} pasien<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Jumlah Sampel", range=[0, counts.max() * 1.22])
    fig.update_xaxes(title_text="Kelas Penyakit")
    return _apply_base_layout(fig, height=380, title="Distribusi 6 Kelas Penyakit Erythemato-Squamous")


def plot_age_distribution(df: pd.DataFrame, class_names: dict[int, str]) -> go.Figure:
    sub = df.dropna(subset=["age"]).copy()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Histogram Usia (n=358)", "Sebaran Usia per Kelas"),
        horizontal_spacing=0.1,
    )
    fig.add_trace(
        go.Histogram(
            x=sub["age"],
            nbinsx=20,
            marker=dict(color="#4F46E5", line=dict(color="#FFFFFF", width=1)),
            opacity=0.88,
            name="Usia",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    for idx, (k, name) in enumerate(class_names.items()):
        vals = sub.loc[sub["class"] == k, "age"]
        fig.add_trace(
            go.Box(
                y=vals,
                name=name,
                boxmean=True,
                marker_color=CLASS_PALETTE[idx % len(CLASS_PALETTE)],
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Usia (tahun)", row=1, col=1)
    fig.update_yaxes(title_text="Frekuensi", row=1, col=1)
    fig.update_yaxes(title_text="Usia (tahun)", row=1, col=2)
    return _apply_base_layout(fig, height=390)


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
        title=dict(text="Heatmap Korelasi Pearson (34 Fitur)", x=0.0, font=dict(size=15, color="#0F172A")),
        height=660,
        margin=dict(l=24, r=24, t=52, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(tickfont=dict(size=9), tickangle=45, automargin=True)
    fig.update_yaxes(tickfont=dict(size=9), autorange="reversed", automargin=True)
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
            fillcolor="rgba(249, 115, 22, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="±1 Std Deviasi",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=conv_df["iterasi"],
            y=conv_df["mean_fitness"],
            mode="lines+markers",
            line=dict(color=GWO_COLOR, width=3.5),
            marker=dict(size=8, color="#EA580C", line=dict(color="#FFFFFF", width=1.5)),
            name="Rata-rata Best Fitness",
            hovertemplate="Iterasi %{x}<br>Rata-rata: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=conv_df["iterasi"],
            y=conv_df["min_fitness"],
            mode="lines+markers",
            line=dict(color="#10B981", width=2.5, dash="dash"),
            marker=dict(size=7, symbol="diamond"),
            name="Run Terbaik (Min)",
            hovertemplate="Iterasi %{x}<br>Min Fitness: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=34,
        line_dash="dot",
        line_color="#4F46E5",
        annotation_text="Stabil (Iter 34)",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="Iterasi GWO", dtick=5)
    fig.update_yaxes(title_text="Nilai Fitness")
    return _apply_base_layout(fig, height=410, title="Kurva Konvergensi Fitness GWO (10 Run)", has_legend=True)


def plot_per_run_comparison(runs_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Akurasi Uji per Run: Baseline vs GWO", "Komposisi Fitur Terpilih GWO"),
        horizontal_spacing=0.1,
    )

    fig.add_trace(
        go.Scatter(
            x=runs_df["run"],
            y=runs_df["base_acc"] * 100,
            mode="lines+markers",
            name="Baseline (34 fitur)",
            line=dict(color=BASELINE_COLOR, width=3),
            marker=dict(size=8),
            hovertemplate="Run %{x}<br>Baseline: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=runs_df["run"],
            y=runs_df["gwo_acc"] * 100,
            mode="lines+markers",
            name="GWO (Fitur Terpilih)",
            line=dict(color=GWO_COLOR, width=3),
            marker=dict(size=9, symbol="diamond"),
            hovertemplate="Run %{x}<br>GWO: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=runs_df["run"],
            y=runs_df["klinis"],
            name="Klinis",
            marker_color=CLINICAL_COLOR,
            hovertemplate="Run %{x}<br>Klinis: %{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=runs_df["run"],
            y=runs_df["histo"],
            name="Histopatologi",
            marker_color=HISTO_COLOR,
            hovertemplate="Run %{x}<br>Histopatologi: %{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Run ke-", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Run ke-", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Akurasi (%)", range=[88, 100], row=1, col=1)
    fig.update_yaxes(title_text="Jumlah Fitur", range=[0, 14], row=1, col=2)
    return _apply_base_layout(fig, height=430, has_legend=True)


def plot_feature_frequency(freq_df: pd.DataFrame) -> go.Figure:
    ordered = freq_df.sort_values(["dipilih_kali", "fitur"], ascending=[True, True])
    colors = [GROUP_COLORS.get(g, "#64748B") for g in ordered["kelompok"]]

    fig = go.Figure(
        go.Bar(
            x=ordered["dipilih_kali"],
            y=ordered["fitur"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=1)),
            text=[f"{int(c)}/10 ({p:.0f}%)" for c, p in zip(ordered["dipilih_kali"], ordered["persen"])],
            textposition="outside",
            customdata=ordered["kelompok"],
            hovertemplate="<b>%{y}</b><br>Kelompok: %{customdata}<br>Terpilih: %{x}/10 run<extra></extra>",
        )
    )
    fig.add_vline(
        x=5,
        line_dash="dash",
        line_color="#4F46E5",
        annotation_text="Konsensus ≥5",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="Frekuensi Terpilih (dari 10 Run)", range=[0, 12.6], dtick=2)
    fig.update_yaxes(title_text="")
    height = max(370, 25 * len(ordered) + 95)
    return _apply_base_layout(fig, height=height, title="Frekuensi Pemilihan Fitur Binary GWO")


def plot_class_feature_profile(
    df: pd.DataFrame,
    features_to_show: list[str],
    class_short: dict[int, str],
) -> go.Figure:
    means = df.groupby("class")[features_to_show].mean().T
    means.columns = [class_short[c] for c in means.columns]

    fig = go.Figure(
        go.Heatmap(
            z=means.values,
            x=means.columns,
            y=means.index,
            colorscale="Portland",
            text=np.round(means.values, 2),
            texttemplate="%{text:.2f}",
            hovertemplate="Fitur: %{y}<br>Kelas: %{x}<br>Rata-rata: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_base_layout(fig, height=380, title="Rata-rata Nilai Fitur Penanda per Kelas (0–3)")


def plot_confusion_matrices(cm_base: np.ndarray, cm_gwo: np.ndarray, labels: list[str]) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Baseline (34 Fitur)", "Binary GWO (Fitur Terpilih)"),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Heatmap(
            z=cm_base,
            x=labels,
            y=labels,
            colorscale="Blues",
            showscale=False,
            text=cm_base,
            texttemplate="%{text}",
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=cm_gwo,
            x=labels,
            y=labels,
            colorscale="Oranges",
            showscale=False,
            text=cm_gwo,
            texttemplate="%{text}",
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(autorange="reversed", title_text="Aktual", row=1, col=1, automargin=True)
    fig.update_yaxes(autorange="reversed", row=1, col=2, automargin=True)
    fig.update_xaxes(title_text="Prediksi", tickangle=30, row=1, col=1, automargin=True)
    fig.update_xaxes(title_text="Prediksi", tickangle=30, row=1, col=2, automargin=True)
    fig.update_layout(
        height=470,
        margin=dict(l=24, r=24, t=54, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_prior_studies_comparison() -> go.Figure:
    """Visual comparison of feature count vs accuracy across studies."""
    studies = [
        "Güvenir (VFI5)",
        "Menai (Boost DT)",
        "Maghooli (CART)",
        "Proyek Baseline",
        "Balbal (NB)",
        "Xie (Hibrida+SVM)",
        "Proyek GWO (Ini)",
    ]
    feats = [34, 34, 34, 34, 18, 11, 7.8]
    accs = [96.20, 96.72, 94.84, 95.00, 99.45, 100.00, 94.59]
    colors = ["#94A3B8", "#94A3B8", "#94A3B8", BASELINE_COLOR, "#0EA5E9", "#10B981", GWO_COLOR]
    positions = [
        "middle left",
        "top left",
        "bottom left",
        "middle right",
        "top center",
        "bottom right",
        "top right",
    ]

    fig = go.Figure(
        go.Scatter(
            x=feats,
            y=accs,
            mode="markers+text",
            text=studies,
            textposition=positions,
            marker=dict(
                size=[13, 13, 13, 17, 15, 15, 22],
                color=colors,
                line=dict(color="#FFFFFF", width=2),
            ),
            hovertemplate="<b>%{text}</b><br>Fitur: %{x}<br>Akurasi: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Jumlah Fitur (lebih kiri lebih ringkas)", range=[2, 42])
    fig.update_yaxes(title_text="Akurasi (%)", range=[93.2, 101.4])
    return _apply_base_layout(fig, height=370, title="Posisi Proyek GWO vs Studi Terdahulu")


def plot_single_live_curve(curve: np.ndarray) -> go.Figure:
    iters = np.arange(1, len(curve) + 1)
    fig = go.Figure(
        go.Scatter(
            x=iters,
            y=curve,
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(249, 115, 22, 0.14)",
            line=dict(color=GWO_COLOR, width=3),
            marker=dict(size=6, color="#EA580C"),
            hovertemplate="Iterasi %{x}<br>Best Fitness: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Iterasi")
    fig.update_yaxes(title_text="Best Fitness")
    return _apply_base_layout(fig, height=340, title="Kurva Konvergensi Live")


def plot_prediction_probabilities(prob_df: pd.DataFrame) -> go.Figure:
    """Horizontal colorful bar chart of Decision Tree predicted probabilities."""
    ordered = prob_df.sort_values("Probabilitas", ascending=True)
    colors = [
        GWO_COLOR if p == ordered["Probabilitas"].max() else "#CBD5E1"
        for p in ordered["Probabilitas"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["Probabilitas"] * 100,
            y=ordered["Penyakit"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=1)),
            text=[f"{p:.1%}" for p in ordered["Probabilitas"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Probabilitas (%)", range=[0, 118])
    fig.update_yaxes(title_text="")
    return _apply_base_layout(fig, height=290, title="Distribusi Probabilitas Prediksi")
