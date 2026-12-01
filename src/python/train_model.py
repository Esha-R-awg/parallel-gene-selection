"""
train_model.py - Random Forest cancer classification using the genes selected by mutual information.

Run from the project root (after running a gene-selection program, e.g. bin/mi_seq):
    python src/python/train_model.py --laptop-id hp_i5

LEAKAGE-SAFE PROCEDURE
  1. data/processed/ already holds a stratified train/test split made BEFORE any selection.
  2. The gene scores (results/selected_genes/<impl>_scores.csv) were computed by the C programs
     from train_X.bin / train_y.bin ONLY - the test samples were never read.
  3. For each K the top-K genes (score descending, gene index ascending) are chosen from those
     training-only scores.
  4. The Random Forest is fitted on the TRAINING samples restricted to those genes.
  5. The test samples, restricted to the SAME gene indices, are used once, for evaluation.
  No hyper-parameter tuning is done, so the test set never influences any choice.
  The script also checks that train and test sample ids do not overlap.

Fixed baseline model (recorded in the output): RandomForestClassifier(n_estimators=200,
random_state=42, default depth). 'K = all genes' is included as the no-selection baseline.

Outputs (in --out-dir, one set per laptop id) :
    classification_<id>.csv  one row per K: accuracy, macro precision/recall/F1, run times
    per_class_<id>.csv       per-class precision / recall / F1 / support for every K
    confusion_<id>.csv       confusion matrix in long format for every K
  and in results/selected_genes/: selected_<implementation>_K<k>.csv for every K
This is an academic experiment, not a clinically validated diagnostic system.
"""
import argparse
import datetime
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import read_gene_major, read_labels  # noqa: E402
from reference_mi import reference_ranking              # noqa: E402


def load_split(data_dir):
    Xtr, g_tr, _ = read_gene_major(os.path.join(data_dir, "train_X.bin"))
    Xte, g_te, _ = read_gene_major(os.path.join(data_dir, "test_X.bin"))
    ytr = read_labels(os.path.join(data_dir, "train_y.bin"))
    yte = read_labels(os.path.join(data_dir, "test_y.bin"))
    assert g_tr == g_te, "train and test have different numbers of genes"
    with open(os.path.join(data_dir, "classes.json")) as f:
        class_to_int = json.load(f)
    classes = [c for c, _ in sorted(class_to_int.items(), key=lambda kv: kv[1])]
    tr_ids = set(pd.read_csv(os.path.join(data_dir, "train_sample_ids.csv"))["sample_id"])
    te_ids = set(pd.read_csv(os.path.join(data_dir, "test_sample_ids.csv"))["sample_id"])
    if tr_ids & te_ids:
        raise ValueError("LEAKAGE: %d samples appear in both train and test" % len(tr_ids & te_ids))
    with open(os.path.join(data_dir, "genes.txt")) as f:
        genes = [l.rstrip("\n") for l in f if l.strip() != ""]
    return Xtr, ytr, Xte, yte, classes, genes


def parse_k_list(text, n_genes):
    ks = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        k = n_genes if tok == "all" else int(tok)
        if k < 1:
            raise ValueError("K must be >= 1")
        ks.append(min(k, n_genes))             # K larger than the gene count is clamped
    return sorted(set(ks))


def evaluate(k, ranking, Xtr, ytr, Xte, yte, a):
    idx = ranking[:k]                          # selected gene indices (from TRAINING-only scores)
    rf = RandomForestClassifier(n_estimators=a.n_estimators, random_state=a.seed, n_jobs=a.n_jobs)
    t0 = time.perf_counter()
    rf.fit(Xtr[:, idx], ytr)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = rf.predict(Xte[:, idx])             # same gene indices applied to the held-out test data
    t_pred = time.perf_counter() - t0
    return idx, pred, t_train, t_pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laptop-id", default=socket.gethostname())
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--scores", default="results/selected_genes/seq_scores.csv",
                    help="scores CSV written by mi_seq / mi_omp / mi_mpi (all give identical scores)")
    ap.add_argument("--implementation", default="sequential", help="label for the result files")
    ap.add_argument("--k-list", default="10,50,100,500,1000,2000",
                    help="comma list of K values; 'all' = every gene")
    ap.add_argument("--no-baseline-all", action="store_true", help="do not add the K = all genes baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out-dir", default="results/classification")
    ap.add_argument("--genes-dir", default="results/selected_genes")
    a = ap.parse_args(argv)

    Xtr, ytr, Xte, yte, classes, genes = load_split(a.data_dir)
    n_genes = Xtr.shape[1]
    sc = pd.read_csv(a.scores)
    if len(sc) != n_genes or not np.array_equal(sc["gene_index"].to_numpy(), np.arange(n_genes)):
        raise ValueError("%s does not contain one score per gene (%d expected, %d found)"
                         % (a.scores, n_genes, len(sc)))
    scores = sc["mi_nats"].to_numpy()
    ranking = reference_ranking(scores)                      # score desc, gene index asc

    k_text = a.k_list + ("" if a.no_baseline_all else ",all")
    ks = parse_k_list(k_text, n_genes)
    print("Train: %d samples | Test: %d samples | Genes: %d | classes: %s"
          % (Xtr.shape[0], Xte.shape[0], n_genes, classes))
    print("K values:", ks, "| model: RandomForest(n_estimators=%d, random_state=%d)" % (a.n_estimators, a.seed))

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = "ml_%s_%s" % (a.laptop_id, stamp)
    split_doc = "stratified 80/20 split, see data/processed/split_config.json"
    main_rows, class_rows, cm_rows = [], [], []
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.genes_dir, exist_ok=True)

    for k in ks:
        idx, pred, t_train, t_pred = evaluate(k, ranking, Xtr, ytr, Xte, yte, a)
        acc = accuracy_score(yte, pred)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        pc, rc, fc, sc_ = precision_recall_fscore_support(yte, pred, labels=range(len(classes)), zero_division=0)
        cm = confusion_matrix(yte, pred, labels=range(len(classes)))
        main_rows.append({
            "experiment_id": exp_id, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "laptop_id": a.laptop_id, "implementation": a.implementation, "selected_gene_count": k,
            "is_baseline_all_genes": k == n_genes, "model_name": "RandomForestClassifier",
            "n_estimators": a.n_estimators, "random_seed": a.seed, "accuracy": acc, "macro_f1": f,
            "macro_precision": p, "macro_recall": r, "training_runtime_seconds": t_train,
            "prediction_runtime_seconds": t_pred, "n_train": len(ytr), "n_test": len(yte),
            "split_configuration": split_doc})
        for ci, c in enumerate(classes):
            class_rows.append({"experiment_id": exp_id, "laptop_id": a.laptop_id,
                               "implementation": a.implementation, "selected_gene_count": k, "class": c,
                               "precision": pc[ci], "recall": rc[ci], "f1": fc[ci], "support": int(sc_[ci])})
            for cj, c2 in enumerate(classes):
                cm_rows.append({"experiment_id": exp_id, "laptop_id": a.laptop_id,
                                "implementation": a.implementation, "selected_gene_count": k,
                                "true_class": c, "predicted_class": c2, "count": int(cm[ci, cj])})
        if k < n_genes:                                       # selected-gene file for this K
            pd.DataFrame({"rank": np.arange(1, k + 1), "gene_index": idx,
                          "gene_id": [genes[i] for i in idx], "mi_nats": scores[idx]}).to_csv(
                os.path.join(a.genes_dir, "selected_%s_K%d.csv" % (a.implementation, k)), index=False)
        print("K=%-6d accuracy=%.4f macroF1=%.4f  train=%.2fs predict=%.3fs"
              % (k, acc, f, t_train, t_pred))

    pd.DataFrame(main_rows).to_csv(os.path.join(a.out_dir, "classification_%s.csv" % a.laptop_id), index=False)
    pd.DataFrame(class_rows).to_csv(os.path.join(a.out_dir, "per_class_%s.csv" % a.laptop_id), index=False)
    pd.DataFrame(cm_rows).to_csv(os.path.join(a.out_dir, "confusion_%s.csv" % a.laptop_id), index=False)
    print("\nWrote classification_%s.csv, per_class_%s.csv, confusion_%s.csv to %s"
          % (a.laptop_id, a.laptop_id, a.laptop_id, a.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
