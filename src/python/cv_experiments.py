"""
cv_experiments.py - robustness experiments for the mutual-information gene filter.

Run from the project root (after prepare_data.py has created data/processed/):
    python src/python/cv_experiments.py                # full run, a few minutes
    python src/python/cv_experiments.py --quick        # tiny run, to check that it works

WHAT IT ANSWERS (the single fixed 80/20 split of train_model.py is only one split):
  1. Repeated stratified k-fold cross-validation (default 5 folds x 3 repeats = 15 test folds).
     Gene scores are recomputed on each TRAINING fold only, so no test sample ever
     influences the selection. K runs from 1 to all genes; Random Forest as in train_model.py.
  2. Two comparison selectors on the same folds: ANOVA F-score, and K randomly chosen genes.
  3. Stability: how much the selected gene set changes from fold to fold (Jaccard overlap).
  4. Label-permutation test: shuffle the labels, repeat selection + classification inside
     the folds; accuracy should fall to about chance.
  5. scikit-learn mutual_info_classif (a k-nearest-neighbour MI estimator) as an external
     reference: accuracy, overlap of the selected genes, and selection time.

The MI scorer here is a NumPy version of the C function gene_mi() (10 equal-width bins,
natural log). On the training split it matches the C program to about 4e-16.

Outputs (in --out-dir, default results/cv): cv_results.csv, cv_summary.csv, stability.csv,
permutation_test.csv, sklearn_comparison.csv and cv_f1_vs_k.png.
"""
import argparse
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import read_gene_major, read_labels  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def mi_scores(X, y, n_classes, bins=10):
    """Mutual information (nats) of every gene with the class, equal-width bins
    from the min and max of THESE samples (same rule as src/c/common/mi_core.h)."""
    Xd = X.astype(np.float64)
    mn, mx = Xd.min(0), Xd.max(0)
    const = ~(mx > mn)
    width = np.where(const, 1.0, (mx - mn) / bins)
    b = np.clip(np.floor((Xd - mn) / width).astype(np.int64), 0, bins - 1)
    n, g = b.shape
    idx = (np.arange(g)[None, :] * bins + b) * n_classes + y[:, None]
    cnt = np.bincount(idx.ravel(), minlength=g * bins * n_classes)
    p = cnt.reshape(g, bins, n_classes).astype(np.float64) / n
    px = p.sum(2, keepdims=True)
    py = p.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(p > 0, p * np.log(p / (px * py)), 0.0)
    s = term.sum((1, 2))
    s[const] = 0.0
    return s


def rank(scores):
    """score descending, gene index ascending (same tie rule as the C code)."""
    return np.lexsort((np.arange(len(scores)), -scores))


def fit_eval(cols, Xtr, ytr, Xte, yte, n_jobs):
    t = time.time()
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=n_jobs)
    rf.fit(Xtr[:, cols], ytr)
    pred = rf.predict(Xte[:, cols])
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro"), time.time() - t


def make_figure(df, path):
    mi = df[df.method == "MI"].groupby("K").macro_f1.agg(["mean", "std"]).reset_index()
    oth = df[df.method != "MI"].groupby(["method", "K"]).macro_f1.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=200)
    ax.errorbar(mi.K, mi["mean"], yerr=mi["std"], color="#1f5fa8", marker="o", ms=3.5, lw=1.4,
                capsize=2, label="Mutual information", zorder=3)
    for m, mk, lab in (("ANOVA-F", "s", "ANOVA F-score"), ("random", "^", "Random genes")):
        d = oth[oth.method == m]
        if len(d):
            ax.errorbar(d.K, d["mean"], yerr=d["std"], color="#b0b0b0", marker=mk, ms=3.5, lw=0.9,
                        capsize=2, ls="--", label=lab, zorder=2)
    ax.set_xscale("log")
    ax.set_ylim(0.5, 1.03)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1k", "10k"]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Genes kept (K)")
    ax.set_ylabel("Macro-F1 (test folds)")
    ax.set_title("Selection matters most below 20 genes", loc="left", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/cv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--perms", type=int, default=20, help="label permutations (0 = skip)")
    ap.add_argument("--skip-sklearn", action="store_true", help="skip the slow mutual_info_classif comparison (~45 s per fold)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the script works")
    a = ap.parse_args()
    if a.quick:
        a.repeats, a.perms, a.skip_sklearn = 1, 2, True
    os.makedirs(a.out_dir, exist_ok=True)

    Xtr0, g, _ = read_gene_major(os.path.join(a.data_dir, "train_X.bin"))
    Xte0, _, _ = read_gene_major(os.path.join(a.data_dir, "test_X.bin"))
    ytr0 = read_labels(os.path.join(a.data_dir, "train_y.bin"))
    yte0 = read_labels(os.path.join(a.data_dir, "test_y.bin"))
    X = np.vstack([Xtr0, Xte0])
    y = np.concatenate([ytr0, yte0])
    G, C = X.shape[1], int(y.max()) + 1
    print(f"samples={X.shape[0]} genes={G} classes={C}  (train+test pooled; every fold re-selects genes)")

    Ks = [1, 2, 3, 5, 10, 20, 50, 100, 500, 1000, 2000, G]
    if a.quick:
        Ks = [5, 10, 100, G]
    cv = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=a.seed)
    rng = np.random.default_rng(a.seed)
    rows, tops = [], {10: [], 100: []}
    t0 = time.time()
    for i, (tr, te) in enumerate(cv.split(X, y)):
        rep, fold = divmod(i, a.folds)
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        ts = time.time()
        order = rank(mi_scores(Xtr, ytr, C))
        tsel = time.time() - ts
        for k in tops:
            tops[k].append(set(order[:k].tolist()))
        F, _ = f_classif(Xtr, ytr)
        order_f = np.lexsort((np.arange(G), -np.nan_to_num(F, nan=0.0)))
        for K in Ks:
            acc, f1, t = fit_eval(order[:K], Xtr, ytr, Xte, yte, a.n_jobs)
            rows.append(dict(repeat=rep, fold=fold, method="MI", K=K, accuracy=acc, macro_f1=f1, fit_s=t, select_s=tsel))
        for K in (10, 100):
            acc, f1, t = fit_eval(order_f[:K], Xtr, ytr, Xte, yte, a.n_jobs)
            rows.append(dict(repeat=rep, fold=fold, method="ANOVA-F", K=K, accuracy=acc, macro_f1=f1, fit_s=t, select_s=np.nan))
            acc, f1, t = fit_eval(rng.choice(G, K, replace=False), Xtr, ytr, Xte, yte, a.n_jobs)
            rows.append(dict(repeat=rep, fold=fold, method="random", K=K, accuracy=acc, macro_f1=f1, fit_s=t, select_s=np.nan))
        print(f"  CV fold {i + 1}/{a.folds * a.repeats} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "cv_results.csv"), index=False)
    summary = (df.groupby(["method", "K"])
                 .agg(acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                      f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                      fit_s=("fit_s", "mean"), n=("accuracy", "size")).reset_index())
    summary.to_csv(os.path.join(a.out_dir, "cv_summary.csv"), index=False)
    print(summary.round(4).to_string(index=False))

    stab = []
    for k, sets in tops.items():
        j = [len(p) / len(q) for p, q in
             ((s1 & s2, s1 | s2) for s1, s2 in itertools.combinations(sets, 2))]
        freq = pd.Series([x for s in sets for x in s]).value_counts()
        stab.append(dict(K=k, mean_jaccard=np.mean(j), min_jaccard=min(j),
                         genes_in_all_folds=int((freq == len(sets)).sum()), distinct_genes=len(freq)))
    stab = pd.DataFrame(stab)
    stab.to_csv(os.path.join(a.out_dir, "stability.csv"), index=False)
    print("\nStability of the selected gene set across folds:\n", stab.round(3).to_string(index=False))

    if a.perms > 0:
        prng = np.random.default_rng(7)
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
        perm = []
        for pi in range(a.perms):
            yp = prng.permutation(y)
            for K in (10, 100):
                accs = []
                for tr, te in skf.split(X, yp):
                    order = rank(mi_scores(X[tr], yp[tr], C))
                    accs.append(fit_eval(order[:K], X[tr], yp[tr], X[te], yp[te], a.n_jobs)[0])
                perm.append(dict(perm=pi, K=K, accuracy=float(np.mean(accs))))
            print(f"  permutation {pi + 1}/{a.perms} done", flush=True)
        perm = pd.DataFrame(perm)
        perm.to_csv(os.path.join(a.out_dir, "permutation_test.csv"), index=False)
        print("\nLabel-permutation accuracy (chance level = majority class "
              f"{np.bincount(y).max() / len(y):.3f}):\n", perm.groupby("K").accuracy.agg(["mean", "min", "max"]).round(4))

    if not a.skip_sklearn:
        skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
        srows = []
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            ts = time.time()
            sk = mutual_info_classif(X[tr], y[tr], random_state=a.seed, n_jobs=a.n_jobs)
            tsk = time.time() - ts
            ours = rank(mi_scores(X[tr], y[tr], C))
            theirs = np.lexsort((np.arange(G), -sk))
            for K in (10, 100):
                a1, f1o, _ = fit_eval(ours[:K], X[tr], y[tr], X[te], y[te], a.n_jobs)
                a2, f1s, _ = fit_eval(theirs[:K], X[tr], y[tr], X[te], y[te], a.n_jobs)
                srows.append(dict(fold=fold, K=K, acc_ours=a1, f1_ours=f1o, acc_sklearn=a2, f1_sklearn=f1s,
                                  top_overlap=len(set(ours[:K]) & set(theirs[:K])) / K, sklearn_select_s=tsk))
            print(f"  sklearn comparison fold {fold + 1}/{a.folds} done", flush=True)
        pd.DataFrame(srows).to_csv(os.path.join(a.out_dir, "sklearn_comparison.csv"), index=False)

    make_figure(df, os.path.join(a.out_dir, "cv_f1_vs_k.png"))
    print(f"\nAll outputs written to {a.out_dir}/  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
