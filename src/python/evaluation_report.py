"""
evaluation_report.py - a readable evaluation report for the cancer classifier.

It READS the files written by train_model.py (nothing is recomputed or typed in) and produces
what a biology / machine-learning audience expects:
  * a classification report (per-class precision, recall, F1, support + macro / weighted averages)
  * the confusion matrix as a picture (counts, and as % of each true class)
  * per-class metric bars
  * accuracy / macro-F1 versus the number of selected genes

Run from the project root (after train_model.py):
    python src/python/evaluation_report.py --laptop-id hp_i5 --k 100

Outputs in results/plots/ :
    evaluation_report_K<k>_<id>.txt, confusion_K<k>_<id>.png, per_class_K<k>_<id>.png,
    metrics_vs_K_<id>.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402


def load(cls_dir, laptop):
    paths = {n: os.path.join(cls_dir, "%s_%s.csv" % (n, laptop)) for n in ("classification", "per_class", "confusion")}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing %s - run: python src/python/train_model.py --laptop-id %s"
                                % (", ".join(os.path.basename(m) for m in missing), laptop))
    return {n: pd.read_csv(p) for n, p in paths.items()}


def classification_report_text(main_row, pc, k, laptop):
    n = int(pc["support"].sum())
    w = pc["support"] / pc["support"].sum()
    lines = ["CLASSIFICATION REPORT", "=====================",
             "Model: %s (%d trees, random seed %d)" % (main_row["model_name"], main_row["n_estimators"],
                                                       main_row["random_seed"]),
             "Selected genes (K): %d%s" % (k, "  (all genes - no selection)" if main_row["is_baseline_all_genes"] else ""),
             "Evaluated once on the held-out test set: %d samples (laptop: %s)" % (n, laptop), "",
             "%-10s %10s %10s %10s %10s" % ("class", "precision", "recall", "f1-score", "support")]
    for name, p, r, f1, sup in zip(pc["class"], pc["precision"], pc["recall"], pc["f1"], pc["support"]):
        lines.append("%-10s %10.4f %10.4f %10.4f %10d" % (name, p, r, f1, sup))
    lines += ["",
              "%-10s %10s %10s %10.4f %10d" % ("accuracy", "", "", main_row["accuracy"], n),
              "%-10s %10.4f %10.4f %10.4f %10d" % ("macro avg", main_row["macro_precision"], main_row["macro_recall"],
                                                   main_row["macro_f1"], n),
              "%-10s %10.4f %10.4f %10.4f %10d" % ("weighted", (pc["precision"] * w).sum(), (pc["recall"] * w).sum(),
                                                   (pc["f1"] * w).sum(), n), "",
              "One test sample = %.2f%% accuracy. Training time %.2f s, prediction time %.3f s." % (
                  100.0 / n, main_row["training_runtime_seconds"], main_row["prediction_runtime_seconds"]),
              "Academic experiment - not a clinically validated diagnostic system."]
    return "\n".join(lines) + "\n"


def confusion_matrix_of(cm, k):
    g = cm[cm["selected_gene_count"] == k]
    order = list(dict.fromkeys(g["true_class"]))
    return g.pivot(index="true_class", columns="predicted_class", values="count").loc[order, order]


def plot_confusion(mat, k, laptop, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    pct = mat.div(mat.sum(axis=1), axis=0) * 100
    for ax, data, title, fmt in ((axes[0], mat, "Counts (samples)", "%d"),
                                 (axes[1], pct, "% of each true class (= recall on the diagonal)", "%.0f%%")):
        im = ax.imshow(data.values, cmap="Blues", vmin=0, vmax=data.values.max())
        ax.set_xticks(range(len(data.columns)))
        ax.set_xticklabels(data.columns)
        ax.set_yticks(range(len(data.index)))
        ax.set_yticklabels(data.index)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title, fontsize=10)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data.values[i, j]
                ax.text(j, i, fmt % v, ha="center", va="center",
                        color="white" if v > data.values.max() * 0.55 else "black")
    fig.suptitle("Confusion matrix - Random Forest, K = %d genes, held-out test set (%s)" % (k, laptop), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_class(pc, k, laptop, path):
    x = np.arange(len(pc))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (col, label) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"))):
        ax.bar(x + (i - 1) * 0.26, pc[col], 0.26, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n(n=%d)" % (c, s) for c, s in zip(pc["class"], pc["support"])])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Per-class metrics, K = %d genes (%s)" % (k, laptop))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_vs_k(main, laptop, path):
    m = main.sort_values("selected_gene_count")
    n_test = int(m["n_test"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(m["selected_gene_count"], m["accuracy"], "o-", label="Accuracy")
    ax.plot(m["selected_gene_count"], m["macro_f1"], "s--", label="Macro-F1")
    ax.set_xscale("log")
    ax.set_xlabel("Number of selected genes K (log scale)")
    ax.set_ylabel("score")
    lo = min(m["accuracy"].min(), m["macro_f1"].min())
    ax.set_ylim(max(0.0, lo - 0.05), 1.005)
    ax.set_title("Performance vs number of selected genes (%s)\ntest set: %d samples, 1 sample = %.2f%%"
                 % (laptop, n_test, 100.0 / n_test), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laptop-id", required=True)
    ap.add_argument("--k", type=int, default=100, help="number of selected genes to report on")
    ap.add_argument("--classification-dir", default="results/classification")
    ap.add_argument("--out-dir", default="results/plots")
    a = ap.parse_args(argv)

    d = load(a.classification_dir, a.laptop_id)
    ks = sorted(d["classification"]["selected_gene_count"].unique().tolist())
    if a.k not in ks:
        raise SystemExit("K=%d was not evaluated. Available K values: %s" % (a.k, ks))
    os.makedirs(a.out_dir, exist_ok=True)
    row = d["classification"][d["classification"]["selected_gene_count"] == a.k].iloc[0]
    pc = d["per_class"][d["per_class"]["selected_gene_count"] == a.k].reset_index(drop=True)

    text = classification_report_text(row, pc, a.k, a.laptop_id)
    print(text)
    tag = "K%d_%s" % (a.k, a.laptop_id)
    with open(os.path.join(a.out_dir, "evaluation_report_%s.txt" % tag), "w") as f:
        f.write(text)
    plot_confusion(confusion_matrix_of(d["confusion"], a.k), a.k, a.laptop_id,
                   os.path.join(a.out_dir, "confusion_%s.png" % tag))
    plot_per_class(pc, a.k, a.laptop_id, os.path.join(a.out_dir, "per_class_%s.png" % tag))
    plot_vs_k(d["classification"], a.laptop_id, os.path.join(a.out_dir, "metrics_vs_K_%s.png" % a.laptop_id))
    print("Saved report and pictures to", a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
