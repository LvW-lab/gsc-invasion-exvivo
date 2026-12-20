"""Statistics. One brain slice is one data point.

Every condition is compared with the reference condition by a Welch t-test (unequal variances),
Holm-corrected over the other conditions. The Mann-Whitney p-value and Hedges' g are reported
alongside but are not corrected: with the group sizes of this assay (about 3-8 slices) the
Mann-Whitney test often cannot reach p < 0.05 whatever the difference, so it is a check on the
t-test rather than a replacement for it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as ss

__all__ = ["hedges_g", "holm", "compare", "p_text"]


def hedges_g(a, b):
    """Hedges' g of b against a (positive = b larger)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    if sp <= 0:
        return np.nan
    return (1 - 3 / (4 * (len(a) + len(b)) - 9)) * (b.mean() - a.mean()) / sp


def holm(p):
    """Holm-Bonferroni adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def compare(table, col, conditions, reference):
    """Every condition against the reference, for one metric.

    ``table`` holds one row per slice with the columns ``condition`` and ``col``.
    """
    rows = []
    a = table[table.condition == reference][col].dropna().to_numpy(float)
    for c in [c for c in conditions if c != reference]:
        b = table[table.condition == c][col].dropna().to_numpy(float)
        ok = len(a) >= 2 and len(b) >= 2
        rows.append(dict(
            metric=col, condition=c, reference=reference, n_reference=len(a), n=len(b),
            mean_reference=a.mean() if len(a) else np.nan,
            sem_reference=ss.sem(a) if len(a) > 1 else np.nan,
            mean=b.mean() if len(b) else np.nan,
            sem=ss.sem(b) if len(b) > 1 else np.nan,
            ratio_vs_reference=b.mean() / a.mean() if len(a) and len(b) and a.mean() else np.nan,
            hedges_g=hedges_g(a, b),
            p_welch=ss.ttest_ind(b, a, equal_var=False).pvalue if ok else np.nan,
            p_mwu=ss.mannwhitneyu(b, a).pvalue if ok else np.nan))
    if rows:
        adj = holm([r["p_welch"] if np.isfinite(r["p_welch"]) else 1.0 for r in rows])
        for r, p in zip(rows, adj):
            r["p_holm"] = p if np.isfinite(r["p_welch"]) else np.nan
    return pd.DataFrame(rows)


def p_text(p):
    """p-value as it is printed on the figures."""
    if not np.isfinite(p):
        return "n.a."
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.2g}" if p < 0.01 else f"p = {p:.2f}"
