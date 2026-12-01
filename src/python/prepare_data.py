"""
prepare_data.py - validate, split (stratified), and export data for the C programs.

Usage (from the project root):
    python src/python/prepare_data.py --raw-dir data/raw --out-dir data/processed

What it does
  1. Loads data.csv (samples x genes) and labels.csv. Stops on missing values.
  2. Encodes the 5 class names as integers 0..4 (alphabetical; saved in classes.json).
  3. STRATIFIED train/test split FIRST (default 80/20, seed 42). Gene selection will only
     ever see the training part -> no data leakage.
  4. Writes gene-major float32 binaries (see mi_core.h) for train and test, plus
     genes.txt, classes.json, split_config.json and the sample ids of each split.

No scaling is applied: equal-width binning (used by the C code) and tree models are
unaffected by affine / monotone rescaling, so scaling would not change any result.
"""
import argparse
import json
import os
import struct

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def write_gene_major(path, X_samples_by_genes):
    """Write samples x genes matrix as: int32 n_genes, int32 n_samples, float32 gene-major."""
    n_samples, n_genes = X_samples_by_genes.shape
    data = np.ascontiguousarray(X_samples_by_genes.T.astype("<f4"))
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", n_genes, n_samples))
        data.tofile(f)


def write_labels(path, y):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(y)))
        np.asarray(y, dtype="<i4").tofile(f)


def read_gene_major(path):
    """Return (matrix as samples x genes float32, n_genes, n_samples)."""
    with open(path, "rb") as f:
        n_genes, n_samples = struct.unpack("<ii", f.read(8))
        data = np.fromfile(f, dtype="<f4")
    assert data.size == n_genes * n_samples, "file size does not match header"
    return data.reshape(n_genes, n_samples).T.copy(), n_genes, n_samples


def read_labels(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<i", f.read(4))
        y = np.fromfile(f, dtype="<i4")
    assert y.size == n
    return y


def find(raw_dir, name):
    for root, _, files in os.walk(raw_dir):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError("%s not found under %s" % (name, raw_dir))


def prepare(X_df, y_series, out_dir, seed=42, test_size=0.2):
    if X_df.isna().any().any() or y_series.isna().any():
        raise ValueError("Missing values found. Decide on an imputation policy before continuing "
                         "(the UCI dataset is expected to have none).")
    if list(X_df.index) != list(y_series.index):
        raise ValueError("Sample ids in data and labels do not match / are not in the same order.")

    classes = sorted(y_series.unique())
    class_to_int = {c: i for i, c in enumerate(classes)}
    y = y_series.map(class_to_int).to_numpy()

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    tr, te = np.sort(tr), np.sort(te)

    os.makedirs(out_dir, exist_ok=True)
    Xv = X_df.to_numpy()
    write_gene_major(os.path.join(out_dir, "train_X.bin"), Xv[tr])
    write_gene_major(os.path.join(out_dir, "test_X.bin"), Xv[te])
    write_labels(os.path.join(out_dir, "train_y.bin"), y[tr])
    write_labels(os.path.join(out_dir, "test_y.bin"), y[te])
    with open(os.path.join(out_dir, "genes.txt"), "w") as f:
        f.write("\n".join(map(str, X_df.columns)) + "\n")
    with open(os.path.join(out_dir, "classes.json"), "w") as f:
        json.dump(class_to_int, f, indent=2)
    pd.Series(X_df.index[tr]).to_csv(os.path.join(out_dir, "train_sample_ids.csv"), index=False, header=["sample_id"])
    pd.Series(X_df.index[te]).to_csv(os.path.join(out_dir, "test_sample_ids.csv"), index=False, header=["sample_id"])
    cfg = {
        "seed": seed, "test_size": test_size, "stratified": True,
        "n_samples_total": int(len(y)), "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_genes": int(X_df.shape[1]), "class_to_int": class_to_int,
        "train_class_counts": {c: int((y[tr] == i).sum()) for c, i in class_to_int.items()},
        "test_class_counts": {c: int((y[te] == i).sum()) for c, i in class_to_int.items()},
    }
    with open(os.path.join(out_dir, "split_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    X = pd.read_csv(find(a.raw_dir, "data.csv"), index_col=0)
    lab = pd.read_csv(find(a.raw_dir, "labels.csv"), index_col=0)
    y = lab.iloc[:, -1]
    if X.shape[0] != len(y) and X.shape[1] == len(y):
        print("Transposing data.csv (genes were rows).")
        X = X.T
    cfg = prepare(X, y, a.out_dir, a.seed, a.test_size)
    print(json.dumps(cfg, indent=2))
    print("\nWrote binaries to", a.out_dir)


if __name__ == "__main__":
    main()
