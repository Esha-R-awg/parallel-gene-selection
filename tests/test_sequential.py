"""
Tests for Phase 1-2: data export, sequential C implementation, ranking rules.
Run from the project root:   pytest -q
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))

from prepare_data import prepare, read_gene_major, read_labels  # noqa: E402
from reference_mi import reference_ranking, reference_scores     # noqa: E402

SEQ = os.path.join(ROOT, "bin", "mi_seq")
CLASSES = ["BRCA", "COAD", "KIRC", "LUAD", "PRAD"]


@pytest.fixture(scope="session", autouse=True)
def build():
    subprocess.run(["make", "-C", ROOT], check=True, capture_output=True)


def make_dataset(tmp_path, n=100, g=60, seed=0, constant_genes=(), duplicate_pairs=()):
    rng = np.random.default_rng(seed)
    y = np.array(CLASSES)[np.arange(n) % 5]
    X = rng.normal(size=(n, g))
    for j in range(min(8, g)):                     # a few genuinely informative genes
        X[:, j] += (np.arange(n) % 5) * 1.5
    for j in constant_genes:
        X[:, j] = 3.0
    for a, b in duplicate_pairs:
        X[:, b] = X[:, a]
    ids = ["sample_%d" % i for i in range(n)]
    Xdf = pd.DataFrame(X, index=ids, columns=["gene_%d" % j for j in range(g)])
    ydf = pd.Series(y, index=ids)
    out = tmp_path / "proc"
    prepare(Xdf, ydf, str(out), seed=42, test_size=0.2)
    return str(out)


def run_seq(proc, tmp_path, k=10, bins=10, reps=2, tag="seq"):
    prefix = str(tmp_path / tag)
    r = subprocess.run([SEQ, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                        "--genes", proc + "/genes.txt", "--k", str(k), "--bins", str(bins),
                        "--reps", str(reps), "--out", prefix],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return pd.read_csv(prefix + "_scores.csv"), pd.read_csv(prefix + "_topk.csv"), r.stdout


def test_export_roundtrip_and_split_is_stratified(tmp_path):
    proc = make_dataset(tmp_path)
    X, g, n = read_gene_major(proc + "/train_X.bin")
    y = read_labels(proc + "/train_y.bin")
    assert (g, n) == (60, 80) and X.shape == (80, 60) and len(y) == 80
    assert np.bincount(y).tolist() == [16] * 5            # stratified 80/20 of 20 per class
    tr = set(pd.read_csv(proc + "/train_sample_ids.csv")["sample_id"])
    te = set(pd.read_csv(proc + "/test_sample_ids.csv")["sample_id"])
    assert not tr & te                                    # no overlap -> no leakage via split


def test_missing_values_are_rejected(tmp_path):
    ids = ["s%d" % i for i in range(10)]
    X = pd.DataFrame(np.random.rand(10, 4), index=ids, columns=list("abcd"))
    X.iloc[2, 1] = np.nan
    y = pd.Series(["BRCA", "KIRC"] * 5, index=ids)
    with pytest.raises(ValueError):
        prepare(X, y, str(tmp_path / "p"))


def test_c_scores_match_independent_reference(tmp_path):
    proc = make_dataset(tmp_path)
    scores, _, _ = run_seq(proc, tmp_path)
    X, _, _ = read_gene_major(proc + "/train_X.bin")
    y = read_labels(proc + "/train_y.bin")
    ref = reference_scores(X, y, 10)
    assert np.max(np.abs(scores["mi_nats"].to_numpy() - ref)) < 1e-9
    assert np.array_equal(reference_ranking(scores["mi_nats"].to_numpy()),
                          reference_ranking(ref))


def test_informative_genes_rank_first(tmp_path):
    proc = make_dataset(tmp_path, g=200)
    _, topk, _ = run_seq(proc, tmp_path, k=8)
    assert set(topk["gene_index"]) == set(range(8))


def test_constant_gene_scores_zero(tmp_path):
    proc = make_dataset(tmp_path, constant_genes=(20, 21))
    scores, _, _ = run_seq(proc, tmp_path)
    assert scores.loc[[20, 21], "mi_nats"].tolist() == [0.0, 0.0]


def test_ties_broken_by_gene_index(tmp_path):
    proc = make_dataset(tmp_path, g=60, duplicate_pairs=((0, 30), (1, 40)))
    scores, topk, _ = run_seq(proc, tmp_path, k=60)
    assert scores.loc[0, "mi_nats"] == scores.loc[30, "mi_nats"]
    ranks = dict(zip(topk["gene_index"], topk["rank"]))
    assert ranks[0] < ranks[30] and ranks[1] < ranks[40]   # smaller index first on a tie


def test_k_larger_than_gene_count_is_clamped(tmp_path):
    proc = make_dataset(tmp_path, g=25)
    _, topk, _ = run_seq(proc, tmp_path, k=1000)
    assert len(topk) == 25 and topk["gene_index"].is_unique


def test_scores_are_nonnegative_and_bounded(tmp_path):
    proc = make_dataset(tmp_path)
    scores, _, _ = run_seq(proc, tmp_path)
    s = scores["mi_nats"].to_numpy()
    assert (s >= -1e-12).all() and (s <= np.log(5) + 1e-9).all()   # I(X;Y) <= H(Y) <= ln(5)


def test_result_lines_are_machine_readable(tmp_path):
    proc = make_dataset(tmp_path)
    _, _, stdout = run_seq(proc, tmp_path, reps=3)
    results = [l for l in stdout.splitlines() if l.startswith("RESULT,")]
    assert len(results) == 3 and all("selection_s=" in l for l in results)
