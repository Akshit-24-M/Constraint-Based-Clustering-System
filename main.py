"""
main.py
=======
Entry point for the Constraint-Based Clustering System.

Pipeline:
  1. Load & preprocess Mall Customers dataset
  2. Elbow method to confirm optimal k
  3. Generate constraints (logic-based + random)
  4. Run Standard K-Means (baseline)
  5. Run COP-KMeans (constrained)
  6. Evaluate both models
  7. Generate all visualizations
  8. Print summary report

Usage:
    python main.py                        # default (k=5, logic constraints)
    python main.py --k 4                  # override number of clusters
    python main.py --constraint random    # use random constraints
    python main.py --constraint combined  # logic + random mixed
    python main.py --genre                # include Genre feature
    python main.py --log-level DEBUG      # verbose logging
"""

import argparse
import logging
import os
import sys
import time
import warnings

import numpy as np
from sklearn.cluster import KMeans

# Suppress sklearn convergence warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# ── Set stdout encoding to UTF-8 for Windows compatibility ────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


# ──────────────────────────────────────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> None:
    """Configure root logger to write to stdout + file."""
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("clustering_run.log", mode="w", encoding="utf-8"),
        ],
    )

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Local module imports
# ──────────────────────────────────────────────────────────────────────────────
from src.data.load_data import prepare_data, DEFAULT_FEATURES
from src.constraints.constraint_generator import get_constraints
from src.models.constrained_kmeans import COPKMeans, ConstraintViolationError
from src.evaluation.metrics import evaluate_clustering, print_metrics, compare_models
from src.visualization.plot_clusters import (
    cluster_scatter_2d,
    constraint_overlay,
    before_after_comparison,
    radar_cluster_profile,
    elbow_curve,
    metric_bar_comparison,
    cluster_size_pie,
    feature_correlation_matrix,
    accuracy_matrix,
)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DATASET_PATH  = "data/raw/Mall_Customers.csv"
DEFAULT_K     = 5      # 5 natural segments for Mall Customers
ELBOW_K_RANGE = range(2, 11)
RANDOM_SEED   = 42

SEP  = "=" * 65
SEP2 = "-" * 65


# ══════════════════════════════════════════════════════════════════════════════
# Elbow Method
# ══════════════════════════════════════════════════════════════════════════════

def run_elbow_method(X: np.ndarray, k_range=ELBOW_K_RANGE) -> tuple:
    """
    Compute K-Means WCSS inertia for each k in k_range.

    Returns
    -------
    k_values     : list[int]
    inertia_vals : list[float]
    """
    logger.info("Running elbow method for k in %s", list(k_range))
    k_values, inertia_vals = [], []
    for k in k_range:
        km = KMeans(
            n_clusters=k, init="k-means++", n_init=10,
            random_state=RANDOM_SEED, max_iter=300
        )
        km.fit(X)
        k_values.append(k)
        inertia_vals.append(km.inertia_)
        logger.debug("  k=%d -> inertia=%.2f", k, km.inertia_)
    return k_values, inertia_vals


# ══════════════════════════════════════════════════════════════════════════════
# Baseline K-Means
# ══════════════════════════════════════════════════════════════════════════════

def run_baseline_kmeans(X: np.ndarray, k: int) -> tuple:
    """
    Fit standard K-Means (scikit-learn).

    Returns
    -------
    labels    : np.ndarray  (n,)
    centroids : np.ndarray  (k, d)
    """
    logger.info("Fitting baseline K-Means: k=%d, seed=%d", k, RANDOM_SEED)
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=500,
        random_state=RANDOM_SEED,
        tol=1e-4,
    )
    km.fit(X)
    logger.info(
        "Baseline K-Means: converged in %d iters | inertia=%.4f",
        km.n_iter_, km.inertia_
    )
    return km.labels_, km.cluster_centers_


# ══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace) -> None:
    k               = args.k
    constraint_mode = args.constraint
    include_genre   = args.genre
    log_level       = args.log_level
    n_constraints   = args.n_constraints

    setup_logging(log_level)

    print("\n" + SEP)
    print("   Constraint-Based Clustering System  |  Mall Customers")
    print(SEP)
    print(f"   k={k} | constraints={constraint_mode} | n_constraints={n_constraints} | genre={include_genre}")
    print(SEP + "\n")

    t0 = time.time()

    # ── STEP 1: Data ──────────────────────────────────────────────────────────
    logger.info("--- STEP 1: Data Loading & Preprocessing ---")
    print("[1/8] Loading and preprocessing data ...")
    X, df_clean, scaler = prepare_data(DATASET_PATH, include_genre=include_genre)
    features = (["Genre"] + DEFAULT_FEATURES) if include_genre else DEFAULT_FEATURES
    print(f"      OK: {len(df_clean)} customers | {X.shape[1]} features: {features}\n")

    # ── STEP 2: Elbow ─────────────────────────────────────────────────────────
    logger.info("--- STEP 2: Elbow Method ---")
    print("[2/8] Running elbow method (k=2..10) ...")
    k_vals, inertia_vals = run_elbow_method(X)
    elbow_path = elbow_curve(inertia_vals, k_vals, best_k=k)
    print(f"      OK: saved -> {elbow_path}\n")

    # ── STEP 3: Constraints ───────────────────────────────────────────────────
    logger.info("--- STEP 3: Constraint Generation ---")
    print(f"[3/8] Generating '{constraint_mode}' constraints ({n_constraints} ML + {n_constraints} CL) ...")
    must_link, cannot_link = get_constraints(
        X, df_clean,
        mode=constraint_mode,
        n_ml=n_constraints,
        n_cl=n_constraints,
        seed=RANDOM_SEED,
    )
    print(f"      OK: Must-Link={len(must_link)} | Cannot-Link={len(cannot_link)}\n")

    # ── STEP 4: Baseline K-Means ──────────────────────────────────────────────
    logger.info("--- STEP 4: Baseline K-Means ---")
    print("[4/8] Training baseline K-Means ...")
    baseline_labels, baseline_centroids = run_baseline_kmeans(X, k)
    unique_bl, counts_bl = np.unique(baseline_labels, return_counts=True)
    print(f"      OK: cluster sizes = {dict(zip(unique_bl.tolist(), counts_bl.tolist()))}\n")

    # ── STEP 5: COP-KMeans ───────────────────────────────────────────────────
    logger.info("--- STEP 5: COP-KMeans ---")
    print("[5/8] Training COP-KMeans (constraint-guided) ...")
    cop = COPKMeans(
        k=k,
        max_iter=300,
        n_init=15,
        init="kmeans++",
        seed=RANDOM_SEED,
        tol=1e-4,
        strict_mode=False,      # soft fallback for real-world constraint sets
    )
    try:
        cop.fit(X, must_link, cannot_link)
        cop_labels    = cop.labels_
        cop_centroids = cop.centroids_
        unique_cl, counts_cl = np.unique(cop_labels, return_counts=True)
        print(f"      OK: inertia={cop.inertia_:.4f} | iters={cop.n_iter_} "
              f"| soft_violations={cop.n_violations_}")
        print(f"      cluster sizes = {dict(zip(unique_cl.tolist(), counts_cl.tolist()))}\n")
    except ConstraintViolationError as exc:
        logger.error("COP-KMeans failed: %s", exc)
        print(f"\n[ERROR] COP-KMeans failed: {exc}")
        print("  --> Try: --constraint random  OR  reduce --n-constraints\n")
        sys.exit(1)

    # ── STEP 6: Evaluation ────────────────────────────────────────────────────
    logger.info("--- STEP 6: Evaluation ---")
    print("[6/8] Evaluating models ...")
    baseline_metrics = evaluate_clustering(
        X, baseline_labels, baseline_centroids,
        must_link, cannot_link,
        model_name="K-Means (Baseline)",
    )
    cop_metrics = evaluate_clustering(
        X, cop_labels, cop_centroids,
        must_link, cannot_link,
        reference_labels=baseline_labels,
        model_name="COP-KMeans",
    )
    print_metrics(baseline_metrics)
    print_metrics(cop_metrics)
    compare_models(baseline_metrics, cop_metrics)

    # ── STEP 7: Visualizations ────────────────────────────────────────────────
    logger.info("--- STEP 7: Visualizations ---")
    print("[7/8] Generating visualizations ...")

    cluster_scatter_2d(
        X, baseline_labels, baseline_centroids,
        title="K-Means Customer Segments (PCA 2D)",
        filename="baseline_scatter.png",
    )
    cluster_scatter_2d(
        X, cop_labels, cop_centroids,
        title="COP-KMeans Customer Segments (PCA 2D)",
        filename="cop_scatter.png",
    )
    constraint_overlay(
        X, cop_labels, must_link, cannot_link,
        title="Constraint Visualization on COP-KMeans Clusters",
        filename="constraint_overlay.png",
    )
    before_after_comparison(
        X, baseline_labels, cop_labels,
        baseline_centroids, cop_centroids,
        filename="before_after.png",
    )
    radar_cluster_profile(
        df_clean, cop_labels,
        features=DEFAULT_FEATURES,
        title="COP-KMeans Cluster Feature Profiles (Radar)",
        filename="radar_profiles.png",
    )
    metric_bar_comparison(
        baseline_metrics, cop_metrics,
        filename="metric_comparison.png",
    )
    cluster_size_pie(
        baseline_labels, cop_labels,
        filename="cluster_sizes.png",
    )
    feature_correlation_matrix(
        df_clean,
        features=features,
        filename="correlation_matrix.png",
    )
    accuracy_matrix(
        baseline_labels,
        cop_labels,
        filename="accuracy_matrix.png",
    )

    elapsed = time.time() - t0

    print("\n      All 9 plots saved to: outputs/\n")

    # ── STEP 8: Segment Summary ───────────────────────────────────────────────
    logger.info("--- STEP 8: Segment Summary ---")
    print("[8/8] Customer segment profiles (COP-KMeans):\n")
    _print_segment_summary(df_clean, cop_labels, k)

    print("\n" + SEP)
    print("  [DONE]  All outputs saved to the 'outputs/' directory")
    print(f"  Runtime : {elapsed:.1f}s")
    print("  Log     : clustering_run.log")
    print(SEP + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Segment Summary Printer
# ══════════════════════════════════════════════════════════════════════════════

def _print_segment_summary(df_clean, labels, k: int) -> None:
    """Print a human-readable business-level summary of each cluster."""
    df = df_clean.copy()
    df["Cluster"] = labels

    print(SEP)
    print("  CUSTOMER SEGMENT PROFILES")
    print(SEP)

    for c in range(k):
        seg        = df[df["Cluster"] == c]
        age_mean   = seg["Age"].mean()
        inc_mean   = seg["Annual Income (k$)"].mean()
        score_mean = seg["Spending Score (1-100)"].mean()
        genre_dist = seg["Genre"].value_counts(normalize=True).to_dict()
        female_pct = genre_dist.get("Female", 0) * 100

        # Auto-label segment
        if score_mean >= 65 and inc_mean >= 65:
            tag = "High Income, High Spender [Premium]"
        elif score_mean <= 40 and inc_mean >= 60:
            tag = "High Income, Low Spender [Savers]"
        elif score_mean >= 60 and inc_mean <= 45:
            tag = "Low Income, High Spender [Impulsive]"
        elif score_mean <= 45 and inc_mean <= 45:
            tag = "Low Income, Low Spender [Cautious]"
        else:
            tag = "Average / Moderate Segment"

        print(f"\n  Cluster {c} -- {tag}")
        print(f"    Customers      : {len(seg)}")
        print(f"    Avg Age        : {age_mean:.1f} yrs")
        print(f"    Avg Income     : ${inc_mean:.1f}k")
        print(f"    Avg Spending   : {score_mean:.1f}/100")
        print(f"    Female Share   : {female_pct:.0f}%")

    print("\n" + SEP + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Constraint-Based Clustering System -- Mall Customers Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--k",            type=int, default=DEFAULT_K,
                        help="Number of clusters")
    parser.add_argument("--constraint",   type=str, default="logic",
                        choices=["logic", "random", "combined"],
                        help="Constraint generation strategy")
    parser.add_argument("--n-constraints",type=int, default=60, dest="n_constraints",
                        help="Must-Link and Cannot-Link pairs each")
    parser.add_argument("--genre",        action="store_true",
                        help="Include Genre as a clustering feature")
    parser.add_argument("--log-level",    type=str, default="INFO", dest="log_level",
                        choices=["DEBUG","INFO","WARNING","ERROR"],
                        help="Logging verbosity")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
