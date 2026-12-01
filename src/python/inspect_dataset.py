"""
inspect_dataset.py - verify the downloaded dataset BEFORE any preprocessing.

Usage (from the project root):
    python src/python/inspect_dataset.py --raw-dir data/raw

Checks: file names, shape, orientation, ID columns, dtypes, missing values,
duplicate rows, constant genes, value range, class distribution, and whether
the numbers match the first-review PPT (801 samples, 20,531 genes, 5 classes).
Writes a copy of the report to docs/dataset_report.txt.
"""
import argparse
import os
import sys

import pandas as pd

EXPECTED = {"samples": 801, "genes": 20531, "classes": 5}
EXPECTED_LABELS = {"BRCA", "KIRC", "COAD", "LUAD", "PRAD"}


def find_files(raw_dir):
    found = {}
    for root, _, files in os.walk(raw_dir):
        for f in files:
            found[f] = os.path.join(root, f)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--report", default="docs/dataset_report.txt")
    args = ap.parse_args()

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    files = find_files(args.raw_dir)
    out("Files found under %s:" % args.raw_dir)
    for name, path in sorted(files.items()):
        out("  %-35s %10.1f KB" % (name, os.path.getsize(path) / 1024))
    if "data.csv" not in files or "labels.csv" not in files:
        out("\nERROR: expected data.csv and labels.csv. If you downloaded a .tar.gz/.zip, "
            "extract it so these two files are inside data/raw/ (any subfolder is fine).")
        sys.exit(1)

    X = pd.read_csv(files["data.csv"], index_col=0)
    lab = pd.read_csv(files["labels.csv"], index_col=0)

    out("\n--- data.csv ---")
    out("shape (rows x columns): %s" % (X.shape,))
    out("first 3 row ids   : %s" % list(X.index[:3]))
    out("first 3 col names : %s" % list(X.columns[:3]))
    out("dtypes            : %s" % X.dtypes.value_counts().to_dict())
    out("--- labels.csv ---")
    out("shape: %s | columns: %s" % (lab.shape, list(lab.columns)))
    out("first 3 rows:\n%s" % lab.head(3).to_string())

    # orientation
    if X.shape[0] == lab.shape[0]:
        out("\nOrientation: samples are ROWS, genes are COLUMNS (matches labels.csv row count).")
    elif X.shape[1] == lab.shape[0]:
        out("\nOrientation: genes are ROWS, samples are COLUMNS -> prepare_data.py must transpose.")
    else:
        out("\nWARNING: neither dimension of data.csv matches labels.csv (%d)." % lab.shape[0])

    out("ids identical in both files (same order): %s" % (list(X.index) == list(lab.index)))

    # content checks
    out("\n--- content checks ---")
    out("missing values in X : %d" % int(X.isna().sum().sum()))
    out("missing values in y : %d" % int(lab.isna().sum().sum()))
    out("duplicate sample rows: %d" % int(X.duplicated().sum()))
    out("constant genes (zero variance): %d" % int((X.nunique() <= 1).sum()))
    out("all-zero genes               : %d" % int(((X == 0).all()).sum()))
    out("value range: min=%.4f max=%.4f mean=%.4f" % (X.values.min(), X.values.max(), X.values.mean()))

    y = lab.iloc[:, -1]
    out("\nclass distribution:\n%s" % y.value_counts().to_string())

    # compare with the PPT
    out("\n--- comparison with first-review PPT ---")
    n_s, n_g = (X.shape if X.shape[0] == lab.shape[0] else X.shape[::-1])
    out("samples : %d (PPT: %d) %s" % (n_s, EXPECTED["samples"], "OK" if n_s == EXPECTED["samples"] else "MISMATCH"))
    out("genes   : %d (PPT: %d) %s" % (n_g, EXPECTED["genes"], "OK" if n_g == EXPECTED["genes"] else "MISMATCH"))
    out("classes : %d (PPT: %d) %s" % (y.nunique(), EXPECTED["classes"], "OK" if y.nunique() == EXPECTED["classes"] else "MISMATCH"))
    out("labels  : %s %s" % (sorted(y.unique()), "OK" if set(y.unique()) == EXPECTED_LABELS else "MISMATCH"))

    out("\nPatient-wise split note: sample ids look like %r. If they are anonymous (e.g. "
        "sample_0 ... sample_800) there is NO patient id column, so a patient-wise split "
        "cannot be done and this must be stated as a limitation." % list(X.index[:2]))

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nReport saved to", args.report)


if __name__ == "__main__":
    main()
