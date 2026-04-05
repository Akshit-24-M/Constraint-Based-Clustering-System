"""
metrics.py
==========
Evaluation metrics for clustering quality and constraint satisfaction.

Metrics implemented:
  1. Silhouette Score          — measures cluster cohesion / separation
  2. Davies-Bouldin Index      — lower is better (intra/inter cluster ratio)
  3. Calinski-Harabasz Score   — higher is better (between/within variance ratio)
  4. Constraint Satisfaction Rate (CSR) — % of constraints satisfied by labelling
  5. Adjusted Rand Index (ARI) — compares two labelling assignments
  6. Inertia (WCSS)            — within-cluster sum of squares
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

logger = logging.getLogger(__name__)

# Type alias
ConstraintList = List[Tuple[int, int]]


# ──────────────────────────────────────────────────────────────────────────────
# Constraint Satisfaction Rate
# ──────────────────────────────────────────────────────────────────────────────

def constraint_satisfaction_rate(
    labels:      np.ndarray,
    must_link:   ConstraintList,
    cannot_link: ConstraintList,
) -> dict:
    """
    Compute how many constraints are satisfied by a given labelling.

    A Must-Link   (i, j) is satisfied when labels[i] == labels[j].
    A Cannot-Link (i, j) is satisfied when labels[i] != labels[j].

    Parameters
    ----------
    labels      : cluster assignment array
    must_link   : list of (i, j) Must-Link pairs
    cannot_link : list of (i, j) Cannot-Link pairs

    Returns
    -------
    dict with keys:
      ml_satisfied, ml_total, ml_rate,
      cl_satisfied, cl_total, cl_rate,
      overall_rate
    """
    # Must-Link
    ml_satisfied = sum(1 for (i, j) in must_link if labels[i] == labels[j])
    ml_total     = len(must_link)
    ml_rate      = ml_satisfied / ml_total if ml_total > 0 else 1.0

    # Cannot-Link
    cl_satisfied = sum(1 for (i, j) in cannot_link if labels[i] != labels[j])
    cl_total     = len(cannot_link)
    cl_rate      = cl_satisfied / cl_total if cl_total > 0 else 1.0

    total_satisfied = ml_satisfied + cl_satisfied
    total_constraints = ml_total + cl_total
    overall_rate = total_satisfied / total_constraints if total_constraints > 0 else 1.0

    return {
        "ml_satisfied":  ml_satisfied,
        "ml_total":      ml_total,
        "ml_rate":       round(ml_rate * 100, 2),
        "cl_satisfied":  cl_satisfied,
        "cl_total":      cl_total,
        "cl_rate":       round(cl_rate * 100, 2),
        "overall_rate":  round(overall_rate * 100, 2),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Inertia (WCSS)
# ──────────────────────────────────────────────────────────────────────────────

def compute_inertia(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    """
    Within-Cluster Sum of Squares (WCSS / Inertia).

    Parameters
    ----------
    X         : (n, d) feature matrix
    labels    : cluster assignment array
    centroids : (k, d) centroid matrix

    Returns
    -------
    float — total WCSS
    """
    inertia = 0.0
    for i, x in enumerate(X):
        inertia += float(np.linalg.norm(x - centroids[labels[i]]) ** 2)
    return round(inertia, 4)


# ──────────────────────────────────────────────────────────────────────────────
# Full Evaluation Suite
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_clustering(
    X:             np.ndarray,
    labels:        np.ndarray,
    centroids:     np.ndarray,
    must_link:     ConstraintList,
    cannot_link:   ConstraintList,
    reference_labels: Optional[np.ndarray] = None,
    model_name:    str = "Model",
) -> dict:
    """
    Comprehensive evaluation of a clustering result.

    Parameters
    ----------
    X                : (n, d) feature matrix
    labels           : cluster assignment array (n,)
    centroids        : (k, d) centroid matrix
    must_link        : Must-Link constraint list
    cannot_link      : Cannot-Link constraint list
    reference_labels : optional reference labelling for ARI (e.g., baseline labels)
    model_name       : string tag for logging

    Returns
    -------
    dict of all computed metrics
    """
    logger.info("Evaluating clustering: %s", model_name)
    results: dict = {"model": model_name}

    n_clusters = len(np.unique(labels))

    # ── Silhouette Score ────────────────────────────────────────────────────
    if n_clusters >= 2 and n_clusters < len(X):
        sil = silhouette_score(X, labels)
        results["silhouette_score"] = round(float(sil), 4)
    else:
        results["silhouette_score"] = None
        logger.warning("Silhouette score requires 2 <= k < n_samples.")

    # ── Davies-Bouldin Index ────────────────────────────────────────────────
    if n_clusters >= 2:
        try:
            db = davies_bouldin_score(X, labels)
            results["davies_bouldin_index"] = round(float(db), 4)
        except Exception as exc:
            results["davies_bouldin_index"] = None
            logger.warning("Davies-Bouldin failed: %s", exc)
    else:
        results["davies_bouldin_index"] = None

    # ── Calinski-Harabász Score ─────────────────────────────────────────────
    if n_clusters >= 2:
        try:
            ch = calinski_harabasz_score(X, labels)
            results["calinski_harabasz_score"] = round(float(ch), 4)
        except Exception as exc:
            results["calinski_harabasz_score"] = None
            logger.warning("Calinski-Harabasz failed: %s", exc)
    else:
        results["calinski_harabasz_score"] = None

    # ── Inertia ─────────────────────────────────────────────────────────────
    results["inertia"] = compute_inertia(X, labels, centroids)

    # ── Constraint Satisfaction Rate ────────────────────────────────────────
    csr = constraint_satisfaction_rate(labels, must_link, cannot_link)
    results.update(csr)

    # ── Adjusted Rand Index ─────────────────────────────────────────────────
    if reference_labels is not None:
        ari = adjusted_rand_score(reference_labels, labels)
        results["adjusted_rand_index"] = round(float(ari), 4)
    else:
        results["adjusted_rand_index"] = None

    # ── Cluster size distribution ───────────────────────────────────────────
    unique, counts = np.unique(labels, return_counts=True)
    results["cluster_sizes"] = dict(zip(unique.tolist(), counts.tolist()))
    results["n_clusters"]    = int(n_clusters)

    # ── Log summary ──────────────────────────────────────────────────────────
    logger.info(
        "[%s] Silhouette=%.4f | DB=%.4f | CH=%.2f | Inertia=%.2f | CSR=%.1f%%",
        model_name,
        results["silhouette_score"]        or float("nan"),
        results["davies_bouldin_index"]    or float("nan"),
        results["calinski_harabasz_score"] or float("nan"),
        results["inertia"],
        results["overall_rate"],
    )
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Pretty Print
# ──────────────────────────────────────────────────────────────────────────────

def print_metrics(metrics: dict) -> None:
    """Print a nicely formatted metrics summary to stdout."""
    print("\n" + "=" * 60)
    print(f"  [ Evaluation Report: {metrics.get('model', 'Unknown')} ]")
    print("=" * 60)
    print(f"  Clusters             : {metrics.get('n_clusters')}")
    print(f"  Silhouette Score     : {metrics.get('silhouette_score')}")
    print(f"  Davies-Bouldin Index : {metrics.get('davies_bouldin_index')}")
    print(f"  Calinski-Harabasz   : {metrics.get('calinski_harabasz_score')}")
    print(f"  Inertia (WCSS)      : {metrics.get('inertia')}")
    print("-" * 60)
    print(f"  Must-Link Satisfied  : {metrics.get('ml_satisfied')}/{metrics.get('ml_total')} "
          f"({metrics.get('ml_rate')}%)")
    print(f"  Cannot-Link Satisfied: {metrics.get('cl_satisfied')}/{metrics.get('cl_total')} "
          f"({metrics.get('cl_rate')}%)")
    print(f"  Overall CSR          : {metrics.get('overall_rate')}%")
    if metrics.get("adjusted_rand_index") is not None:
        print(f"  Adjusted Rand Index  : {metrics.get('adjusted_rand_index')}")
    print("-" * 60)
    sizes = metrics.get("cluster_sizes", {})
    for c, sz in sorted(sizes.items()):
        print(f"    Cluster {c}: {sz} customers")
    print("=" * 60 + "\n")


def compare_models(baseline_metrics: dict, cop_metrics: dict) -> None:
    """Print a side-by-side comparison of baseline K-Means vs COP-KMeans."""
    print("\n" + "=" * 70)
    print("  [VS]  K-Means Baseline  vs  COP-KMeans (Constrained)")
    print("=" * 70)
    rows = [
        ("Silhouette Score",      "silhouette_score",        "[up] better"),
        ("Davies-Bouldin Index",  "davies_bouldin_index",    "[dn] better"),
        ("Calinski-Harabasz",     "calinski_harabasz_score", "[up] better"),
        ("Inertia (WCSS)",        "inertia",                 "[dn] better"),
        ("Must-Link Rate (%)",    "ml_rate",                 "[up] better"),
        ("Cannot-Link Rate (%)",  "cl_rate",                 "[up] better"),
        ("Overall CSR (%)",       "overall_rate",            "[up] better"),
    ]
    fmt = "  {:<28} {:>14} {:>14}   {}"
    print(fmt.format("Metric", "Baseline", "COP-KMeans", "Direction"))
    print("  " + "-" * 68)
    for label, key, direction in rows:
        bv = baseline_metrics.get(key)
        cv = cop_metrics.get(key)
        bstr = f"{bv:.4f}" if isinstance(bv, float) else str(bv)
        cstr = f"{cv:.4f}" if isinstance(cv, float) else str(cv)
        print(fmt.format(label, bstr, cstr, direction))
    print("=" * 70 + "\n")
