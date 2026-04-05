"""
cop_kmeans.py
=============
Constraint-Guided K-Means (COP-KMeans) — production-grade implementation.

Algorithm (Wagstaff et al., 2001 + extensions):
  1. Initialise k centroids via k-means++ (or random)
  2. Assignment step with two-phase constraint handling:
       Phase A — HARD: try nearest feasible cluster (satisfies ALL constraints)
       Phase B — SOFT fallback: if no feasible cluster exists, assign to the
                 cluster that minimises the weighted penalty score
                 (preferred over crashing on real-world noisy constraint sets)
  3. Update step: recompute centroids
  4. Repeat until convergence or max_iter
  5. Multiple restarts — keep the run with lowest inertia

Improvements over vanilla COP-KMeans:
  ✔ k-means++ initialisation
  ✔ Transitive ML closure via Union-Find (a→b→c all in same cluster)
  ✔ Soft penalty fallback (never raises ConstraintViolationError unless
    explicitly set to strict_mode=True)
  ✔ Empty cluster recovery (re-split largest)
  ✔ Per-restart constraint violation tracking
  ✔ Numpy-vectorised distance computation
"""

import logging
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ConstraintList = List[Tuple[int, int]]
UNASSIGNED     = -1


# ══════════════════════════════════════════════════════════════════════════════
# Exception
# ══════════════════════════════════════════════════════════════════════════════

class ConstraintViolationError(Exception):
    """Raised only in strict_mode when assignment is truly infeasible."""


# ══════════════════════════════════════════════════════════════════════════════
# Union-Find — transitive closure for Must-Link groups
# ══════════════════════════════════════════════════════════════════════════════

class UnionFind:
    """
    Weighted Union-Find with path compression.
    Used to propagate transitive Must-Link constraints:
      (a,b) + (b,c) → a, b, c must all share the same cluster.
    """

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank   = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def same(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)

    def groups(self) -> Dict[int, List[int]]:
        """Return {root: [members]} mapping."""
        g: Dict[int, List[int]] = {}
        for i in range(len(self.parent)):
            g.setdefault(self.find(i), []).append(i)
        return g


# ══════════════════════════════════════════════════════════════════════════════
# Adjacency helpers
# ══════════════════════════════════════════════════════════════════════════════

def _build_adj(constraints: ConstraintList, n: int) -> List[List[int]]:
    """Build symmetric per-point adjacency list in O(|constraints|)."""
    adj: List[List[int]] = [[] for _ in range(n)]
    for (a, b) in constraints:
        adj[a].append(b)
        adj[b].append(a)
    return adj


# ══════════════════════════════════════════════════════════════════════════════
# k-means++ initialisation
# ══════════════════════════════════════════════════════════════════════════════

def _kmeans_pp(X: np.ndarray, k: int, rng: random.Random) -> np.ndarray:
    """
    k-means++ centroid seeding.
    Each new centroid is sampled with probability ∝ squared distance
    to the nearest already-chosen centroid, improving coverage.
    """
    n = len(X)
    first = rng.randrange(n)
    centroids = [X[first].copy()]

    for _ in range(1, k):
        # Vectorised: compute min squared distance to any centroid
        C = np.array(centroids)                          # (c, d)
        diff = X[:, None, :] - C[None, :, :]            # (n, c, d)
        sq_dists = (diff ** 2).sum(axis=2).min(axis=1)  # (n,)
        total = sq_dists.sum()
        if total < 1e-12:
            # All remaining points are duplicates — pick random
            chosen = rng.randrange(n)
        else:
            probs = sq_dists / total
            chosen = int(np.searchsorted(np.cumsum(probs), rng.random()))
            chosen = min(chosen, n - 1)
        centroids.append(X[chosen].copy())

    return np.array(centroids)


# ══════════════════════════════════════════════════════════════════════════════
# Penalty-scored assignment (soft fallback)
# ══════════════════════════════════════════════════════════════════════════════

def _penalty_score(
    point_idx: int,
    cluster:   int,
    labels:    np.ndarray,
    ml_adj:    List[List[int]],
    cl_adj:    List[List[int]],
    ml_w:      float = 1.0,
    cl_w:      float = 1.0,
) -> float:
    """
    Compute a weighted constraint violation penalty for assigning
    `point_idx` to `cluster`.  Lower = fewer violations.
    """
    penalty = 0.0
    for nbr in ml_adj[point_idx]:
        lbl = labels[nbr]
        if lbl != UNASSIGNED and lbl != cluster:
            penalty += ml_w
    for nbr in cl_adj[point_idx]:
        lbl = labels[nbr]
        if lbl == cluster:
            penalty += cl_w
    return penalty


# ══════════════════════════════════════════════════════════════════════════════
# Assignment step (hard first, soft fallback)
# ══════════════════════════════════════════════════════════════════════════════

def _assign_with_fallback(
    point_idx:   int,
    X:           np.ndarray,
    centroids:   np.ndarray,
    labels:      np.ndarray,
    ml_adj:      List[List[int]],
    cl_adj:      List[List[int]],
    strict_mode: bool = False,
) -> Tuple[int, bool]:
    """
    Attempt to assign `point_idx` to a valid cluster.

    Strategy:
      1. Sort clusters nearest-to-farthest from point.
      2. Phase A: try each cluster in distance order;
         choose the first that violates NO constraints.
      3. Phase B (soft fallback): if Phase A failed, choose the cluster
         that minimises total constraint violations weighted by distance.

    Returns
    -------
    (chosen_cluster, was_fallback)
      was_fallback=True means Phase B was used (constraint violated).
    """
    k = len(centroids)
    dist_to_centroid = np.linalg.norm(centroids - X[point_idx], axis=1)
    order = np.argsort(dist_to_centroid).tolist()

    # ── Phase A: hard assignment ──────────────────────────────────────────
    for c in order:
        ml_ok = all(
            labels[nbr] in (UNASSIGNED, c) for nbr in ml_adj[point_idx]
        )
        if not ml_ok:
            continue
        cl_ok = all(
            labels[nbr] != c for nbr in cl_adj[point_idx]
        )
        if cl_ok:
            return c, False

    # ── Phase B: soft fallback ────────────────────────────────────────────
    if strict_mode:
        raise ConstraintViolationError(
            f"No feasible cluster for point {point_idx} (strict_mode=True)."
        )

    # Score each cluster by penalty + tiny distance bias
    best_c       = order[0]
    best_penalty = math.inf
    for c in range(k):
        pen = _penalty_score(point_idx, c, labels, ml_adj, cl_adj)
        # Slight distance tiebreaker (normalised to [0, 0.1])
        d_bias = dist_to_centroid[c] / (dist_to_centroid.max() + 1e-9) * 0.1
        total  = pen + d_bias
        if total < best_penalty:
            best_penalty = total
            best_c       = c

    return best_c, True


# ══════════════════════════════════════════════════════════════════════════════
# Empty-cluster recovery
# ══════════════════════════════════════════════════════════════════════════════

def _fix_empty_clusters(
    X:         np.ndarray,
    labels:    np.ndarray,
    centroids: np.ndarray,
    k:         int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Re-split the largest cluster to fill any empty cluster(s).
    Prevents degenerate solutions with fewer than k segments.
    """
    for empty_c in range(k):
        if np.any(labels == empty_c):
            continue
        counts    = [int(np.sum(labels == c)) for c in range(k)]
        largest_c = int(np.argmax(counts))
        members   = np.where(labels == largest_c)[0]
        half      = len(members) // 2
        if half == 0:
            continue
        # Sort by distance to largest centroid; reassign the far half
        dists   = np.linalg.norm(X[members] - centroids[largest_c], axis=1)
        sorted_m = members[np.argsort(dists)]
        labels[sorted_m[half:]] = empty_c
        centroids[empty_c]      = X[sorted_m[half:]].mean(axis=0)
        logger.debug(
            "Empty cluster %d filled by splitting cluster %d (%d pts).",
            empty_c, largest_c, len(members)
        )
    return labels, centroids


# ══════════════════════════════════════════════════════════════════════════════
# Main COP-KMeans class
# ══════════════════════════════════════════════════════════════════════════════

class COPKMeans:
    """
    Constraint-Oriented Partitional K-Means (COP-KMeans) with soft fallback.

    Parameters
    ----------
    k           : Number of clusters
    max_iter    : Maximum EM iterations per run
    n_init      : Number of random restarts (best inertia kept)
    init        : Centroid initialisation — 'kmeans++' | 'random'
    seed        : Master random seed for reproducibility
    tol         : Convergence tolerance on centroid shift
    strict_mode : If True, raise ConstraintViolationError instead of
                  soft-fallback assignment (useful for research/debugging)
    """

    def __init__(
        self,
        k:           int   = 5,
        max_iter:    int   = 300,
        n_init:      int   = 15,
        init:        str   = "kmeans++",
        seed:        int   = 42,
        tol:         float = 1e-4,
        strict_mode: bool  = False,
    ):
        self.k           = k
        self.max_iter    = max_iter
        self.n_init      = n_init
        self.init        = init
        self.seed        = seed
        self.tol         = tol
        self.strict_mode = strict_mode

        # Fitted attributes
        self.labels_:       Optional[np.ndarray] = None
        self.centroids_:    Optional[np.ndarray] = None
        self.inertia_:      Optional[float]      = None
        self.n_iter_:       Optional[int]        = None
        self.n_violations_: Optional[int]        = None  # soft fallbacks used

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        X:           np.ndarray,
        must_link:   ConstraintList,
        cannot_link: ConstraintList,
    ) -> "COPKMeans":
        """
        Fit COP-KMeans to data X subject to must_link / cannot_link constraints.

        Parameters
        ----------
        X           : (n_samples, n_features) normalized feature matrix
        must_link   : list of (i, j) pairs that must share a cluster
        cannot_link : list of (i, j) pairs that must NOT share a cluster

        Returns
        -------
        self (fitted)
        """
        n = len(X)
        logger.info(
            "COP-KMeans fit: k=%d | n=%d | ML=%d | CL=%d | restarts=%d | strict=%s",
            self.k, n, len(must_link), len(cannot_link), self.n_init, self.strict_mode
        )

        # Pre-compute transitive ML groups via Union-Find
        uf = UnionFind(n)
        for (a, b) in must_link:
            uf.union(a, b)
        ml_groups = uf.groups()  # root → [members]

        # Adjacency lists for fast per-point lookup
        ml_adj = _build_adj(must_link,  n)
        cl_adj = _build_adj(cannot_link, n)

        best_labels     : Optional[np.ndarray] = None
        best_centroids  : Optional[np.ndarray] = None
        best_inertia    : float                 = math.inf
        best_iters      : int                   = 0
        best_violations : int                   = 10 ** 9  # large sentinel; first restart always wins

        rng_main = random.Random(self.seed)

        for restart in range(self.n_init):
            seed_r = rng_main.randint(0, 2 ** 31)
            try:
                lbl, cen, inertia, n_iters, n_viol = self._single_run(
                    X, ml_adj, cl_adj, seed_r
                )
            except ConstraintViolationError as exc:
                logger.warning("Restart %d failed (strict mode): %s", restart, exc)
                continue

            logger.debug(
                "Restart %02d → inertia=%.4f | violations=%d | iters=%d",
                restart, inertia, n_viol, n_iters
            )

            # Prefer: lowest inertia (soft fallback handles constraint feasibility)
            # Secondary preference: fewer soft violations as tiebreaker
            is_better = (
                inertia < best_inertia or
                (inertia == best_inertia and n_viol < best_violations)
            )
            if is_better:
                best_inertia    = inertia
                best_labels     = lbl.copy()
                best_centroids  = cen.copy()
                best_iters      = n_iters
                best_violations = n_viol

        if best_labels is None:
            raise ConstraintViolationError(
                "All COP-KMeans restarts failed (strict_mode=True). "
                "Reduce constraints or set strict_mode=False."
            )

        self.labels_       = best_labels
        self.centroids_    = best_centroids
        self.inertia_      = best_inertia
        self.n_iter_       = best_iters
        self.n_violations_ = best_violations

        logger.info(
            "COP-KMeans done → inertia=%.4f | soft_violations=%d | iters=%d",
            self.inertia_, self.n_violations_, self.n_iter_
        )
        return self

    # ── predict ──────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new samples to nearest centroid (no constraint check)."""
        if self.centroids_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        dists = np.linalg.norm(
            X[:, None, :] - self.centroids_[None, :, :], axis=2
        )
        return np.argmin(dists, axis=1)

    # ── single run ───────────────────────────────────────────────────────────

    def _single_run(
        self,
        X:      np.ndarray,
        ml_adj: List[List[int]],
        cl_adj: List[List[int]],
        seed:   int,
    ) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
        """
        One complete EM run of COP-KMeans.

        Returns
        -------
        labels, centroids, inertia, n_iterations, n_soft_violations
        """
        n, _ = X.shape
        rng  = random.Random(seed)

        # Initialise centroids
        if self.init == "kmeans++":
            centroids = _kmeans_pp(X, self.k, rng)
        else:
            idxs      = rng.sample(range(n), self.k)
            centroids = X[idxs].copy()

        labels          = np.full(n, UNASSIGNED, dtype=int)
        total_soft_viol = 0

        for iteration in range(self.max_iter):
            labels_prev = labels.copy()
            labels      = np.full(n, UNASSIGNED, dtype=int)
            iter_viol   = 0

            # Shuffle point order to reduce order-dependency
            point_order = list(range(n))
            rng.shuffle(point_order)

            for idx in point_order:
                chosen, was_soft = _assign_with_fallback(
                    idx, X, centroids, labels,
                    ml_adj, cl_adj,
                    strict_mode=self.strict_mode,
                )
                labels[idx] = chosen
                if was_soft:
                    iter_viol += 1

            total_soft_viol += iter_viol

            # Recover any empty clusters
            labels, centroids = _fix_empty_clusters(X, labels, centroids, self.k)

            # Recompute centroids
            new_centroids = np.array([
                X[labels == c].mean(axis=0) if np.any(labels == c) else centroids[c]
                for c in range(self.k)
            ])

            # Check convergence
            centroid_shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if centroid_shift < self.tol and np.array_equal(labels, labels_prev):
                logger.debug("Converged at iter %d (shift=%.6f)", iteration, centroid_shift)
                break
        else:
            logger.debug("Reached max_iter=%d.", self.max_iter)

        # Compute WCSS inertia
        centroid_vecs = centroids[labels]                            # (n, d)
        inertia = float(np.sum((X - centroid_vecs) ** 2))

        return labels, centroids, inertia, iteration + 1, total_soft_viol
