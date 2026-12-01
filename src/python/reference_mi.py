"""
reference_mi.py - independent check of the C implementations.

It applies the SAME binning rule as mi_core.h, but computes mutual information with
scikit-learn's mutual_info_score (natural log = nats). So this validates the MI formula
and our C code, given identical bins. It is NOT the same as sklearn's mutual_info_classif
(a k-nearest-neighbour estimator for continuous data) - that gives different numbers.

Usage:
    python src/python/reference_mi.py --x data/processed/train_X.bin \
        --y data/processed/train_y.bin --scores results/selected_genes/seq_scores.csv --bins 10
    python src/python/reference_mi.py ... --compare other_scores.csv   # e.g. OpenMP vs sequential (exact match required)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import read_gene_major, read_labels  # noqa: E402


def bin_gene(col, B):
    col = col.astype(np.float64)
    mn, mx = col.min(), col.max()
    if not mx > mn:
        return np.zeros(col.shape[0], dtype=np.int64)
    width = (mx - mn) / B
    b = np.floor((col - mn) / width).astype(np.int64)
    return np.clip(b, 0, B - 1)


def reference_scores(X_samples_by_genes, y, B):
    return np.array([mutual_info_score(y, bin_gene(X_samples_by_genes[:, j], B))
                     for j in range(X_samples_by_genes.shape[1])])


def reference_ranking(scores):
    """score DESC, gene index ASC - same rule as the C code."""
    return np.lexsort((np.arange(len(scores)), -scores))


def compare(a, b, tol=1e-9):
    """Compare two score vectors.

    Returns (max_abs_diff, exact_same_ranking, ranking_equivalent, n_positions_differ).

    exact_same_ranking : the two rankings list the genes in exactly the same order.
    ranking_equivalent : wherever the order differs, the genes that swapped have scores
                         within `tol` of each other, i.e. only floating-point near-ties
                         were ordered differently (expected vs an independent
                         implementation, because the summation order differs).
    """
    diff = float(np.max(np.abs(a - b))) if len(a) else 0.0
    ra, rb = reference_ranking(a), reference_ranking(b)
    exact = bool(np.array_equal(ra, rb))
    n_diff = int(np.sum(ra != rb))
    equiv = bool(np.max(np.abs(a[ra] - a[rb])) <= tol) if len(a) else True
    return diff, exact, equiv, n_diff


def report(diff, exact, equiv, n_diff, tol, strict):
    ok = diff <= tol and (exact if strict else equiv)
    print("max |score difference| = %.3e (tolerance %.0e)" % (diff, tol))
    print("ranking exactly identical : %s%s" % (
        exact, "" if exact else "  (%d positions differ)" % n_diff))
    if not exact:
        print("ranking equivalent within tolerance: %s" % equiv)
    print("PASS = %s  (%s comparison)" % (ok, "STRICT exact" if strict else "tolerance-aware"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--scores", required=True, help="scores CSV written by a C program")
    ap.add_argument("--compare", help="second scores CSV to compare with the first")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()

    c_scores = pd.read_csv(a.scores)["mi_nats"].to_numpy()
    if a.compare:
        o = pd.read_csv(a.compare)["mi_nats"].to_numpy()
        assert len(o) == len(c_scores), "different number of genes"
        # Two outputs of OUR OWN C code (e.g. sequential vs OpenMP) run the identical
        # arithmetic, so they must agree EXACTLY: tolerance 0 and identical ranking.
        diff, exact, equiv, n_diff = compare(c_scores, o, 0.0)
        ok = report(diff, exact, equiv, n_diff, 0.0, strict=True)
        sys.exit(0 if ok else 1)

    X, n_genes, n_samples = read_gene_major(a.x)
    y = read_labels(a.y)
    assert len(c_scores) == n_genes, "score file has %d genes, data has %d" % (len(c_scores), n_genes)
    ref = reference_scores(X, y, a.bins)
    print("C vs scikit-learn mutual_info_score on identical bins:")
    diff, exact, equiv, n_diff = compare(c_scores, ref, a.tol)
    ok = report(diff, exact, equiv, n_diff, a.tol, strict=False)
    # does the near-tie reordering change which genes are selected?
    r_c, r_ref = reference_ranking(c_scores), reference_ranking(ref)
    for k in (100, 500, 1000, 2000):
        if k <= len(c_scores):
            same = set(r_c[:k]) == set(r_ref[:k])
            print("  top-%-5d gene set identical: %s" % (k, same))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
