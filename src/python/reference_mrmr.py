"""
reference_mrmr.py - independent Python reference for the C mRMR programs (mrmr_seq / mrmr_omp / mrmr_mpi).

It uses scikit-learn's mutual_info_score (not the project's C code or counting code) on the same
discretised genes, and the same greedy rule:
    first gene : argmax I(gene; class)
    step t >= 1: argmax over unselected genes of  I(gene; class) - (1/t) * sum_{s selected} I(gene; s)
Ties go to the lower gene index (np.argmax returns the first maximum).

Two functions:
    reference_mrmr(X, y, k, bins)       slow, uses mutual_info_score for every pair (small data / tests)
    fast_mrmr(X, y, k, bins)            vectorised NumPy counting, same result, fast enough for the real
                                        data inside cross-validation (used by cv_experiments.py)

Run as a script to compare a C output file with the reference on the real training data:
    python src/python/reference_mrmr.py --x data/processed/train_X.bin --y data/processed/train_y.bin \
        --selected results/selected_genes/mrmr_seq_topk.csv --k 20
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_mi import bin_gene  # noqa: E402
from prepare_data import read_gene_major, read_labels  # noqa: E402


def bin_matrix(X, bins):
    """samples x genes float matrix -> samples x genes int64 bins (same rule as the C code)."""
    return np.stack([bin_gene(X[:, j], bins) for j in range(X.shape[1])], axis=1)


def reference_mrmr(X, y, k, bins=10):
    Bm = bin_matrix(X, bins)
    G = Bm.shape[1]
    k = min(k, G)
    rel = np.array([mutual_info_score(y, Bm[:, j]) for j in range(G)])
    red = np.zeros(G)
    chosen, scores = [], []
    selected = np.zeros(G, dtype=bool)
    for t in range(k):
        if t == 0:
            score = rel.copy()
        else:
            last = chosen[-1]
            for j in range(G):
                if not selected[j]:
                    red[j] += mutual_info_score(Bm[:, j], Bm[:, last])
            score = rel - red / t
        score[selected] = -np.inf
        g = int(np.argmax(score))
        chosen.append(g)
        scores.append(float(score[g]))
        selected[g] = True
    return np.array(chosen), np.array(scores), rel


def fast_mrmr(X, y, k, bins=10, n_classes=None):
    """Vectorised version: pair MI by bincount over (gene, bin_a, bin_b). Same rule as above."""
    Xd = X.astype(np.float64)
    n, G = Xd.shape
    k = min(k, G)
    mn, mx = Xd.min(0), Xd.max(0)
    const = ~(mx > mn)
    w = np.where(const, 1.0, (mx - mn) / bins)
    Bm = np.clip(np.floor((Xd - mn) / w).astype(np.int64), 0, bins - 1)
    Bm[:, const] = 0
    C = int(y.max()) + 1 if n_classes is None else n_classes

    def mi_counts(cnt, N):
        p = cnt / N
        px = p.sum(2, keepdims=True)
        py = p.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(p > 0, p * np.log(p / (px * py)), 0.0)
        return t.sum((1, 2))

    idx = (np.arange(G)[None, :] * bins + Bm) * C + y[:, None]
    rel = mi_counts(np.bincount(idx.ravel(), minlength=G * bins * C).reshape(G, bins, C).astype(np.float64), n)
    rel[const] = 0.0
    red = np.zeros(G)
    selected = np.zeros(G, dtype=bool)
    chosen, scores = [], []
    base = np.arange(G)[None, :] * bins
    for t in range(k):
        if t == 0:
            score = rel.copy()
        else:
            last = Bm[:, chosen[-1]]
            idx = (base + Bm) * bins + last[:, None]
            cnt = np.bincount(idx.ravel(), minlength=G * bins * bins).reshape(G, bins, bins).astype(np.float64)
            red += mi_counts(cnt, n)
            score = rel - red / t
        score[selected] = -np.inf
        g = int(np.argmax(score))
        chosen.append(g)
        scores.append(float(score[g]))
        selected[g] = True
    return np.array(chosen), np.array(scores), rel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", default="data/processed/train_X.bin")
    ap.add_argument("--y", default="data/processed/train_y.bin")
    ap.add_argument("--selected", required=True, help="CSV written by a mrmr_* program")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--bins", type=int, default=10)
    a = ap.parse_args()
    X, _, _ = read_gene_major(a.x)
    y = read_labels(a.y)
    c = pd.read_csv(a.selected)
    k = min(a.k, len(c))
    order, scores, _ = fast_mrmr(X, y, k, a.bins)
    same = np.array_equal(order, c.gene_index.values[:k])
    diff = float(np.max(np.abs(scores - c.mrmr_score.values[:k])))
    print(f"first {k} genes identical to the independent reference: {same}")
    print(f"max |score difference| = {diff:.3g}")
    print("PASS" if same and diff < 1e-9 else "CHECK: order or scores differ")


if __name__ == "__main__":
    main()
