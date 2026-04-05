"""
visualization.py
================
All visualization utilities for the Constraint-Based Clustering project.

Plots produced:
  1. cluster_scatter_2d     — 2D PCA scatter plot of clusters
  2. constraint_overlay     — draw ML (green) / CL (red) lines on scatter
  3. before_after_comparison— side-by-side K-Means vs COP-KMeans
  4. radar_cluster_profile  — radar chart of per-cluster feature means
  5. elbow_curve            — inertia vs k (for choosing k)
  6. metric_bar_comparison  — grouped bar chart comparing metrics
  7. cluster_size_pie       — pie chart of cluster sizes
"""

import logging
import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

# ── Colour palettes ────────────────────────────────────────────────────────────
CLUSTER_COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#34495E", "#F1C40F", "#16A085",
]
ML_COLOR  = "#27AE60"   # green for Must-Link
CL_COLOR  = "#E74C3C"   # red  for Cannot-Link

OUTPUT_DIR = "outputs"


def _ensure_output_dir() -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def _pca2d(X: np.ndarray) -> np.ndarray:
    """Reduce X to 2D via PCA for visualization."""
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(X)


def _cluster_color(c: int) -> str:
    return CLUSTER_COLORS[c % len(CLUSTER_COLORS)]


# ──────────────────────────────────────────────────────────────────────────────
# 1. Cluster Scatter (2D PCA)
# ──────────────────────────────────────────────────────────────────────────────

def cluster_scatter_2d(
    X:          np.ndarray,
    labels:     np.ndarray,
    centroids:  np.ndarray,
    title:      str  = "Cluster Assignment (PCA 2D)",
    filename:   str  = "cluster_scatter.png",
    show:       bool = False,
) -> str:
    """
    Plot a 2D PCA scatter of clustered data points.

    Parameters
    ----------
    X          : (n, d) feature matrix
    labels     : cluster assignments
    centroids  : (k, d) centroid matrix
    title      : plot title
    filename   : output filename (saved to outputs/)
    show       : if True, call plt.show()

    Returns
    -------
    str : saved file path
    """
    logger.info("Plotting cluster scatter: %s", title)
    X2   = _pca2d(X)
    C2   = _pca2d(centroids) if len(centroids) > 1 else PCA(2).fit(X).transform(centroids)
    k    = len(np.unique(labels))

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    # Plot points
    for c in range(k):
        mask = labels == c
        ax.scatter(
            X2[mask, 0], X2[mask, 1],
            s=60, alpha=0.85, color=_cluster_color(c),
            edgecolors="white", linewidths=0.3,
            label=f"Cluster {c} ({mask.sum()} pts)"
        )

    # Plot centroids as stars
    ax.scatter(
        C2[:, 0], C2[:, 1],
        s=300, marker="*", color="white",
        edgecolors="#F39C12", linewidths=1.5,
        zorder=10, label="Centroids"
    )

    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("PCA Component 1", color="#AAAAAA", fontsize=10)
    ax.set_ylabel("PCA Component 2", color="#AAAAAA", fontsize=10)
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    legend = ax.legend(
        facecolor="#1A1A2E", edgecolor="#333355",
        labelcolor="white", fontsize=9
    )
    fig.tight_layout()

    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 2. Constraint Overlay
# ──────────────────────────────────────────────────────────────────────────────

def constraint_overlay(
    X:          np.ndarray,
    labels:     np.ndarray,
    must_link:  List[Tuple[int, int]],
    cannot_link: List[Tuple[int, int]],
    title:      str  = "Constraint Visualization",
    filename:   str  = "constraint_overlay.png",
    max_lines:  int  = 40,
    show:       bool = False,
) -> str:
    """
    Draw ML (green) and CL (red) constraint lines on top of the cluster scatter.

    Lines are capped at `max_lines` each to avoid over-crowding.
    """
    logger.info("Plotting constraint overlay …")
    X2 = _pca2d(X)
    k  = len(np.unique(labels))

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    # ── Base scatter ──────────────────────────────────────────────────────
    for c in range(k):
        mask = labels == c
        ax.scatter(
            X2[mask, 0], X2[mask, 1],
            s=50, alpha=0.7, color=_cluster_color(c),
            edgecolors="white", linewidths=0.3,
        )

    # ── Must-Link lines (green, dashed) ──────────────────────────────────
    for (i, j) in must_link[:max_lines]:
        ax.plot(
            [X2[i, 0], X2[j, 0]], [X2[i, 1], X2[j, 1]],
            color=ML_COLOR, alpha=0.55, linewidth=0.9, linestyle="--"
        )

    # ── Cannot-Link lines (red, solid) ───────────────────────────────────
    for (i, j) in cannot_link[:max_lines]:
        ax.plot(
            [X2[i, 0], X2[j, 0]], [X2[i, 1], X2[j, 1]],
            color=CL_COLOR, alpha=0.45, linewidth=0.9, linestyle="-"
        )

    # ── Legend ────────────────────────────────────────────────────────────
    legend_elements = [
        mpatches.Patch(facecolor=ML_COLOR, label=f"Must-Link ({len(must_link)} pairs)"),
        mpatches.Patch(facecolor=CL_COLOR, label=f"Cannot-Link ({len(cannot_link)} pairs)"),
    ]
    ax.legend(
        handles=legend_elements, facecolor="#1A1A2E",
        edgecolor="#333355", labelcolor="white", fontsize=9
    )

    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("PCA Component 1", color="#AAAAAA", fontsize=10)
    ax.set_ylabel("PCA Component 2", color="#AAAAAA", fontsize=10)
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 3. Before vs After Comparison
# ──────────────────────────────────────────────────────────────────────────────

def before_after_comparison(
    X:              np.ndarray,
    baseline_labels: np.ndarray,
    cop_labels:     np.ndarray,
    baseline_centroids: np.ndarray,
    cop_centroids:  np.ndarray,
    filename:       str  = "before_after.png",
    show:           bool = False,
) -> str:
    """Side-by-side scatter: K-Means (left) vs COP-KMeans (right)."""
    logger.info("Plotting before/after comparison …")
    X2   = _pca2d(X)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0F0F1A")
    fig.suptitle(
        "Customer Segmentation: K-Means vs COP-KMeans",
        color="white", fontsize=15, fontweight="bold", y=1.01
    )

    datasets = [
        (baseline_labels, baseline_centroids, "Standard K-Means (Baseline)"),
        (cop_labels,      cop_centroids,      "COP-KMeans (Constrained)"),
    ]

    for ax, (lbl, cen, ttl) in zip(axes, datasets):
        ax.set_facecolor("#1A1A2E")
        k = len(np.unique(lbl))
        C2 = _pca2d(cen) if cen.shape[0] > 1 else np.zeros((1, 2))

        for c in range(k):
            mask = lbl == c
            ax.scatter(
                X2[mask, 0], X2[mask, 1],
                s=55, alpha=0.85, color=_cluster_color(c),
                edgecolors="white", linewidths=0.3,
                label=f"Cluster {c}"
            )

        ax.scatter(
            C2[:, 0], C2[:, 1],
            s=280, marker="*", color="white",
            edgecolors="#F39C12", linewidths=1.5, zorder=10
        )

        ax.set_title(ttl, color="white", fontsize=12, fontweight="bold")
        ax.set_xlabel("PCA Comp 1", color="#AAAAAA", fontsize=9)
        ax.set_ylabel("PCA Comp 2", color="#AAAAAA", fontsize=9)
        ax.tick_params(colors="#AAAAAA")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.legend(facecolor="#1A1A2E", edgecolor="#333355",
                  labelcolor="white", fontsize=8)

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 4. Radar / Spider Chart — Cluster Feature Profiles
# ──────────────────────────────────────────────────────────────────────────────

def radar_cluster_profile(
    df_clean:   pd.DataFrame,
    labels:     np.ndarray,
    features:   List[str],
    title:      str  = "Cluster Feature Profiles",
    filename:   str  = "radar_profiles.png",
    show:       bool = False,
) -> str:
    """
    Draw a radar/spider chart comparing the mean feature values per cluster.
    Uses raw (un-normalized) data for interpretability.
    """
    logger.info("Plotting radar cluster profiles …")
    k      = len(np.unique(labels))
    n_feat = len(features)
    angles = np.linspace(0, 2 * np.pi, n_feat, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    # Normalize feature means to [0, 1] per feature for fair radar
    feat_matrix = df_clean[features].values.astype(float)
    feat_min    = feat_matrix.min(axis=0)
    feat_max    = feat_matrix.max(axis=0)
    feat_range  = np.where(feat_max - feat_min == 0, 1, feat_max - feat_min)

    for c in range(k):
        mask   = labels == c
        means  = feat_matrix[mask].mean(axis=0)
        norm   = (means - feat_min) / feat_range
        values = norm.tolist() + [norm[0]]

        ax.plot(angles, values, color=_cluster_color(c),
                linewidth=2, linestyle="-", label=f"Cluster {c}")
        ax.fill(angles, values, color=_cluster_color(c), alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [f.replace(" (k$)", "\n(k$)").replace(" (1-100)", "\n(1-100)")
         for f in features],
        color="white", fontsize=10
    )
    ax.yaxis.set_tick_params(labelleft=False)
    ax.grid(color="#333355", linewidth=0.7)
    ax.spines["polar"].set_edgecolor("#333355")

    ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=20)
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.3, 1.1),
        facecolor="#1A1A2E", edgecolor="#333355",
        labelcolor="white", fontsize=9
    )

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 5. Elbow Curve
# ──────────────────────────────────────────────────────────────────────────────

def elbow_curve(
    inertia_values: List[float],
    k_values:       List[int],
    best_k:         Optional[int] = None,
    filename:       str  = "elbow_curve.png",
    show:           bool = False,
) -> str:
    """Plot inertia vs number of clusters (Elbow Method)."""
    logger.info("Plotting elbow curve …")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    ax.plot(k_values, inertia_values, "o-",
            color="#3498DB", linewidth=2, markersize=7,
            markerfacecolor="white", markeredgecolor="#3498DB")

    if best_k is not None and best_k in k_values:
        idx = k_values.index(best_k)
        ax.axvline(x=best_k, color="#E74C3C", linestyle="--",
                   linewidth=1.5, label=f"Selected k={best_k}")
        ax.scatter([best_k], [inertia_values[idx]],
                   s=150, color="#E74C3C", zorder=10)
        ax.legend(facecolor="#1A1A2E", edgecolor="#333355",
                  labelcolor="white", fontsize=9)

    ax.set_title("Elbow Method — Inertia vs k", color="white",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)", color="#AAAAAA", fontsize=10)
    ax.set_ylabel("Inertia (WCSS)",         color="#AAAAAA", fontsize=10)
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 6. Metric Bar Comparison
# ──────────────────────────────────────────────────────────────────────────────

def metric_bar_comparison(
    baseline_metrics: dict,
    cop_metrics:      dict,
    filename:         str  = "metric_comparison.png",
    show:             bool = False,
) -> str:
    """Grouped bar chart comparing baseline vs COP-KMeans on key metrics."""
    logger.info("Plotting metric bar comparison …")

    metric_keys = [
        ("silhouette_score",        "Silhouette\nScore",       True),
        ("davies_bouldin_index",    "Davies-Bouldin\nIndex",   False),
        ("calinski_harabasz_score", "Calinski-\nHarabász",     True),
        ("overall_rate",            "Constraint\nSat. Rate (%)", True),
    ]

    labels_x = []
    baseline_vals = []
    cop_vals = []
    arrows = []

    for key, label, higher_better in metric_keys:
        bv = baseline_metrics.get(key)
        cv = cop_metrics.get(key)
        if bv is not None and cv is not None:
            labels_x.append(label)
            baseline_vals.append(float(bv))
            cop_vals.append(float(cv))
            arrows.append("↑" if higher_better else "↓")

    x    = np.arange(len(labels_x))
    w    = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    bars1 = ax.bar(x - w/2, baseline_vals, w, label="K-Means (Baseline)",
                   color="#3498DB", alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + w/2, cop_vals,      w, label="COP-KMeans",
                   color="#E74C3C", alpha=0.85, edgecolor="white", linewidth=0.5)

    def _autolabel(bars):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", color="white", fontsize=8
            )

    _autolabel(bars1)
    _autolabel(bars2)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{l}\n{a}" for l, a in zip(labels_x, arrows)],
        color="white", fontsize=9
    )
    ax.tick_params(colors="#AAAAAA")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    ax.set_title("Performance Comparison: K-Means vs COP-KMeans",
                 color="white", fontsize=13, fontweight="bold")
    ax.legend(facecolor="#1A1A2E", edgecolor="#333355",
              labelcolor="white", fontsize=10)

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 7. Cluster Size Pie Charts
# ──────────────────────────────────────────────────────────────────────────────

def cluster_size_pie(
    baseline_labels: np.ndarray,
    cop_labels:      np.ndarray,
    filename:        str  = "cluster_sizes.png",
    show:            bool = False,
) -> str:
    """Pie charts for cluster size distribution for both models."""
    logger.info("Plotting cluster size pie charts …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#0F0F1A")
    fig.suptitle("Cluster Size Distribution", color="white",
                 fontsize=13, fontweight="bold")

    for ax, lbl, ttl in zip(
        axes,
        [baseline_labels, cop_labels],
        ["K-Means (Baseline)", "COP-KMeans"]
    ):
        ax.set_facecolor("#1A1A2E")
        unique, counts = np.unique(lbl, return_counts=True)
        colors = [_cluster_color(c) for c in unique]
        wedges, texts, autotexts = ax.pie(
            counts,
            labels=[f"Cluster {c}" for c in unique],
            colors=colors,
            autopct="%1.1f%%",
            pctdistance=0.8,
            startangle=140,
            wedgeprops=dict(edgecolor="#1A1A2E", linewidth=1.5)
        )
        for text in texts:
            text.set_color("white")
        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontsize(9)
        ax.set_title(ttl, color="white", fontsize=11, fontweight="bold")

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 8. Correlation Matrix
# ──────────────────────────────────────────────────────────────────────────────

def feature_correlation_matrix(
    df_clean: pd.DataFrame,
    features: List[str],
    method: str = "pearson",
    filename: str = "correlation_matrix.png",
    show: bool = False,
) -> str:
    """Plot a feature correlation heatmap using selected clustering features."""
    logger.info("Plotting feature correlation matrix ...")

    corr_df = df_clean[features].copy()
    if "Genre" in corr_df.columns and not np.issubdtype(corr_df["Genre"].dtype, np.number):
        corr_df["Genre"] = corr_df["Genre"].map({"Male": 0, "Female": 1}).fillna(0)

    corr = corr_df.corr(method=method)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    sns.heatmap(
        corr,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="#333355",
        cbar_kws={"shrink": 0.9},
    )

    ax.set_title("Feature Correlation Matrix", color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="white", labelrotation=0)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    colorbar = ax.collections[0].colorbar
    colorbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(colorbar.ax.get_yticklabels(), color="white")

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# 9. Accuracy Matrix (Cluster Agreement)
# ──────────────────────────────────────────────────────────────────────────────

def accuracy_matrix(
    baseline_labels: np.ndarray,
    cop_labels: np.ndarray,
    filename: str = "accuracy_matrix.png",
    show: bool = False,
) -> str:
    """
    Plot a cluster agreement matrix (contingency table) between baseline and COP labels.

    Also computes best-match agreement percentage using Hungarian assignment,
    which acts as a cluster-label permutation-invariant accuracy estimate.
    """
    logger.info("Plotting accuracy matrix (cluster agreement) ...")

    table = pd.crosstab(
        pd.Series(baseline_labels, name="K-Means Cluster"),
        pd.Series(cop_labels, name="COP-KMeans Cluster"),
    )

    cost = -table.values
    row_idx, col_idx = linear_sum_assignment(cost)
    matched = table.values[row_idx, col_idx].sum()
    agreement = 100.0 * matched / max(len(baseline_labels), 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#0F0F1A")
    ax.set_facecolor("#1A1A2E")

    sns.heatmap(
        table,
        ax=ax,
        cmap="YlGnBu",
        annot=True,
        fmt="d",
        linewidths=0.6,
        linecolor="#333355",
        cbar_kws={"shrink": 0.9},
    )

    ax.set_title(
        f"Accuracy Matrix (Best-Match Agreement: {agreement:.2f}%)",
        color="white",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    colorbar = ax.collections[0].colorbar
    colorbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(colorbar.ax.get_yticklabels(), color="white")

    fig.tight_layout()
    path = os.path.join(_ensure_output_dir(), filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Saved: %s", path)
    return path
