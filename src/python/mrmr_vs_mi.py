"""
mrmr_vs_mi.py - does redundancy-aware selection (mRMR) beat plain mutual-information ranking?

Run from the project root (after prepare_data.py):
    python src/python/mrmr_vs_mi.py            # about 5 minutes
    python src/python/mrmr_vs_mi.py --quick    # tiny run to check that it works

Repeated stratified 5-fold cross-validation (default 3 repeats = 15 test folds). In every fold BOTH
selectors are run on the TRAINING samples only, the top-K genes (K = 2 ... 50) feed a Random Forest
(200 trees, seed 42), and macro-F1 / accuracy are measured on the held-out fold. Because greedy mRMR
is incremental, one run of 50 steps gives the selection for every smaller K as well.

Outputs in --out-dir (default results/cv):
    mrmr_vs_mi.csv           one row per fold, method and K
    mrmr_vs_mi_summary.csv   mean and SD over folds (and mean pairwise MI inside the selected set)
    mrmr_vs_mi_paired.csv    per-K paired differences (mRMR - MI): mean, folds better/worse, p-values
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_experiments import fit_eval, mi_scores, rank  # noqa: E402
from prepare_data import read_gene_major, read_labels  # noqa: E402
from reference_mrmr import fast_mrmr  # noqa: E402


def mean_pair_mi(X, genes, bins=10):
    """mean pairwise mutual information among the selected genes (a redundancy measure)."""
    Xd = X[:, genes].astype(np.float64)
    mn, mx = Xd.min(0), Xd.max(0)
    w = np.where(mx > mn, (mx - mn) / bins, 1.0)
    b = np.clip(np.floor((Xd - mn) / w).astype(int), 0, bins - 1)
    v = [mutual_info_score(b[:, i], b[:, j]) for i in range(len(genes)) for j in range(i)]
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/cv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ks", default="2,3,5,10,20,30,50")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.repeats, a.folds, a.ks = 1, 3, "3,10"
    Ks = [int(k) for k in a.ks.split(",")]
    os.makedirs(a.out_dir, exist_ok=True)

    X = np.vstack([read_gene_major(os.path.join(a.data_dir, "train_X.bin"))[0],
                   read_gene_major(os.path.join(a.data_dir, "test_X.bin"))[0]])
    y = np.concatenate([read_labels(os.path.join(a.data_dir, "train_y.bin")),
                        read_labels(os.path.join(a.data_dir, "test_y.bin"))])
    C = int(y.max()) + 1
    cv = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=a.seed)
    rows, t0 = [], time.time()
    for i, (tr, te) in enumerate(cv.split(X, y)):
        rep, fold = divmod(i, a.folds)
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        order = {"MI": rank(mi_scores(Xtr, ytr, C)), "mRMR": fast_mrmr(Xtr, ytr, max(Ks))[0]}
        for K in Ks:
            for name, o in order.items():
                acc, f1, _ = fit_eval(o[:K], Xtr, ytr, Xte, yte, a.n_jobs)
                rows.append(dict(repeat=rep, fold=fold, method=name, K=K, accuracy=acc, macro_f1=f1,
                                 mean_pair_mi=mean_pair_mi(Xtr, o[:K]) if K in (10, max(Ks)) else np.nan))
        print(f"  fold {i + 1}/{a.folds * a.repeats} done ({time.time() - t0:.0f} s)", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out_dir, "mrmr_vs_mi.csv"), index=False)

    g = (d.groupby(["K", "method"])
          .agg(acc=("accuracy", "mean"), acc_sd=("accuracy", "std"), f1=("macro_f1", "mean"),
               f1_sd=("macro_f1", "std"), pair=("mean_pair_mi", "mean")).reset_index())
    g.to_csv(os.path.join(a.out_dir, "mrmr_vs_mi_summary.csv"), index=False)
    paired = []
    for K, s in d.groupby("K"):
        m = s[s.method == "mRMR"].sort_values(["repeat", "fold"]).macro_f1.values
        b = s[s.method == "MI"].sort_values(["repeat", "fold"]).macro_f1.values
        diff = m - b
        p_t = stats.ttest_rel(m, b).pvalue if len(diff) > 1 else np.nan
        p_w = stats.wilcoxon(m, b).pvalue if np.any(diff != 0) and len(diff) > 1 else np.nan
        paired.append(dict(K=K, mean_diff=diff.mean(), sd=diff.std(ddof=1) if len(diff) > 1 else np.nan,
                           folds_better=int((diff > 0).sum()), folds_worse=int((diff < 0).sum()),
                           p_ttest=p_t, p_wilcoxon=p_w))
    paired = pd.DataFrame(paired)
    paired.to_csv(os.path.join(a.out_dir, "mrmr_vs_mi_paired.csv"), index=False)
    pd.set_option("display.width", 200)
    print(g.round(4).to_string(index=False))
    print("\nPaired macro-F1 difference (mRMR - MI). Folds overlap in training data, so p-values are "
          "optimistic and not corrected for the number of K values tested:")
    print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
