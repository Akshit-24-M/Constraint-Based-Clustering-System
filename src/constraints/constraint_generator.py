"""
constraint_generator.py
=======================
Generates Must-Link (ML) and Cannot-Link (CL) constraints for
Constraint-Based Clustering on the Mall Customers dataset.

Two generation strategies are implemented:
  1. **Logic-based** (domain-driven):
       - Must-Link   → customers with very similar Spending Score AND Income
       - Cannot-Link → customers with very different Spending Score OR Income bracket
  2. **Random** (benchmark):
       - Randomly paired customers

Each constraint is a tuple of two sample indices: (i, j), where i < j.

All exports:
  generate_logic_constraints(X, df_clean, ...)  → (must_link, cannot_link)
  generate_random_constraints(n_samples, ...)   → (must_link, cannot_link)
  validate_constraints(must_link, cannot_link, n_samples) → (ml_valid, cl_valid)
  get_constraints(X, df_clean, mode, ...)       → (must_link, cannot_link)
"""

import logging
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
from itertools import combinations

logger = logging.getLogger(__name__)

# Type alias
ConstraintList = List[Tuple[int, int]]


# ──────────────────────────────────────────────────────────────────────────────
# Logic-Based Constraint Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_logic_constraints(
    X: np.ndarray,
    df_clean: pd.DataFrame,
    ml_score_thresh: float = 10.0,
    ml_income_thresh: float = 10.0,
    cl_score_thresh: float = 50.0,
    cl_income_thresh: float = 50.0,
    max_ml: int = 80,
    max_cl: int = 80,
) -> Tuple[ConstraintList, ConstraintList]:
    """
    Generate domain-informed Must-Link / Cannot-Link constraints.

    Must-Link rules (customers ARE similar):
      |Spending_i - Spending_j| <= ml_score_thresh  AND
      |Income_i  - Income_j  | <= ml_income_thresh

    Cannot-Link rules (customers are clearly different):
      |Spending_i - Spending_j| >= cl_score_thresh  OR
      |Income_i  - Income_j  | >= cl_income_thresh

    Parameters
    ----------
    X           : normalized feature matrix (unused here, raw values preferred)
    df_clean    : cleaned raw DataFrame (used for raw column values)
    ml_score_thresh : max Spending Score difference for Must-Link
    ml_income_thresh: max Income difference for Must-Link
    cl_score_thresh : min Spending Score difference for Cannot-Link
    cl_income_thresh: min Income difference for Cannot-Link
    max_ml      : cap on total Must-Link pairs returned
    max_cl      : cap on total Cannot-Link pairs returned

    Returns
    -------
    must_link   : list of (i, j) tuples
    cannot_link : list of (i, j) tuples
    """
    logger.info("Generating logic-based constraints …")

    scores  = df_clean["Spending Score (1-100)"].to_numpy(dtype=float)
    incomes = df_clean["Annual Income (k$)"].to_numpy(dtype=float)
    n       = len(df_clean)

    must_link:   ConstraintList = []
    cannot_link: ConstraintList = []

    # Iterate over all unique pairs — O(n²) but n=200 so ~20k pairs, fine
    for i, j in combinations(range(n), 2):
        delta_score  = abs(scores[i]  - scores[j])
        delta_income = abs(incomes[i] - incomes[j])

        is_similar   = (delta_score  <= ml_score_thresh and
                        delta_income <= ml_income_thresh)
        is_different = (delta_score  >= cl_score_thresh or
                        delta_income >= cl_income_thresh)

        if is_similar:
            must_link.append((i, j))
        elif is_different:
            cannot_link.append((i, j))

    # Random-sample to cap constraint counts (keep variety)
    random.shuffle(must_link)
    random.shuffle(cannot_link)
    must_link   = must_link[:max_ml]
    cannot_link = cannot_link[:max_cl]

    logger.info(
        "Logic constraints → Must-Link: %d | Cannot-Link: %d",
        len(must_link), len(cannot_link)
    )
    return must_link, cannot_link


# ──────────────────────────────────────────────────────────────────────────────
# Random Constraint Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_random_constraints(
    n_samples: int,
    n_ml: int = 50,
    n_cl: int = 50,
    seed: int = 42,
) -> Tuple[ConstraintList, ConstraintList]:
    """
    Generate purely random Must-Link and Cannot-Link constraints.

    Must-Link and Cannot-Link sets are guaranteed to be disjoint.

    Parameters
    ----------
    n_samples : int   — total number of data points
    n_ml      : int   — number of Must-Link pairs to generate
    n_cl      : int   — number of Cannot-Link pairs to generate
    seed      : int   — random seed for reproducibility

    Returns
    -------
    must_link   : list of (i, j)
    cannot_link : list of (i, j)
    """
    logger.info("Generating random constraints (seed=%d) …", seed)
    rng = random.Random(seed)

    must_link:   ConstraintList = []
    cannot_link: ConstraintList = []
    ml_set: set = set()

    def _rand_pair() -> Tuple[int, int]:
        a, b = rng.sample(range(n_samples), 2)
        return (min(a, b), max(a, b))

    # Must-Link pairs
    attempts = 0
    while len(must_link) < n_ml and attempts < n_ml * 20:
        pair = _rand_pair()
        if pair not in ml_set:
            must_link.append(pair)
            ml_set.add(pair)
        attempts += 1

    # Cannot-Link pairs (must not overlap with ML pairs)
    cl_set: set = set()
    attempts = 0
    while len(cannot_link) < n_cl and attempts < n_cl * 20:
        pair = _rand_pair()
        if pair not in ml_set and pair not in cl_set:
            cannot_link.append(pair)
            cl_set.add(pair)
        attempts += 1

    logger.info(
        "Random constraints → Must-Link: %d | Cannot-Link: %d",
        len(must_link), len(cannot_link)
    )
    return must_link, cannot_link


# ──────────────────────────────────────────────────────────────────────────────
# Constraint Validation
# ──────────────────────────────────────────────────────────────────────────────

def validate_constraints(
    must_link:   ConstraintList,
    cannot_link: ConstraintList,
    n_samples:   int,
) -> Tuple[ConstraintList, ConstraintList]:
    """
    Validate and de-conflict constraints:
      - Remove duplicate pairs within each set
      - Remove pairs where i == j (self-constraints)
      - Remove pairs that appear in BOTH ML and CL (conflict → remove from both)
      - Ensure all indices are within [0, n_samples)

    Parameters
    ----------
    must_link   : raw Must-Link list
    cannot_link : raw Cannot-Link list
    n_samples   : total number of data points

    Returns
    -------
    ml_valid  : cleaned Must-Link list
    cl_valid  : cleaned Cannot-Link list
    """
    logger.info("Validating and de-conflicting constraints …")

    def _clean(lst: ConstraintList) -> set:
        cleaned = set()
        for (a, b) in lst:
            a, b = int(a), int(b)
            if a == b:
                continue  # Self-constraint
            if not (0 <= a < n_samples and 0 <= b < n_samples):
                logger.warning("Out-of-range constraint (%d, %d) removed.", a, b)
                continue
            cleaned.add((min(a, b), max(a, b)))
        return cleaned

    ml_set = _clean(must_link)
    cl_set = _clean(cannot_link)

    # Find and remove conflicting pairs (appear in both)
    conflicts = ml_set & cl_set
    if conflicts:
        logger.warning(
            "Removing %d conflicting constraints present in both ML and CL.",
            len(conflicts)
        )
        ml_set -= conflicts
        cl_set -= conflicts

    ml_valid = sorted(ml_set)
    cl_valid = sorted(cl_set)

    logger.info(
        "Validation complete → ML: %d | CL: %d | Conflicts removed: %d",
        len(ml_valid), len(cl_valid), len(conflicts)
    )
    return ml_valid, cl_valid


# ──────────────────────────────────────────────────────────────────────────────
# Unified Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def get_constraints(
    X:         np.ndarray,
    df_clean:  pd.DataFrame,
    mode:      str = "logic",
    n_ml:      int = 60,
    n_cl:      int = 60,
    seed:      int = 42,
) -> Tuple[ConstraintList, ConstraintList]:
    """
    Generate and validate constraints.

    Parameters
    ----------
    X        : normalized feature matrix
    df_clean : cleaned original DataFrame
    mode     : 'logic' | 'random' | 'combined'
    n_ml     : number of Must-Link pairs (for random / combined)
    n_cl     : number of Cannot-Link pairs (for random / combined)
    seed     : random seed

    Returns
    -------
    must_link, cannot_link : validated constraint lists
    """
    n = len(df_clean)

    if mode == "logic":
        ml, cl = generate_logic_constraints(X, df_clean, max_ml=n_ml, max_cl=n_cl)
    elif mode == "random":
        ml, cl = generate_random_constraints(n, n_ml=n_ml, n_cl=n_cl, seed=seed)
    elif mode == "combined":
        ml_l, cl_l = generate_logic_constraints(X, df_clean,
                                                  max_ml=n_ml // 2, max_cl=n_cl // 2)
        ml_r, cl_r = generate_random_constraints(n,
                                                  n_ml=n_ml // 2, n_cl=n_cl // 2,
                                                  seed=seed)
        ml = ml_l + ml_r
        cl = cl_l + cl_r
    else:
        raise ValueError(f"Unknown constraint mode: '{mode}'. "
                         "Choose from 'logic', 'random', 'combined'.")

    ml_valid, cl_valid = validate_constraints(ml, cl, n)
    return ml_valid, cl_valid
