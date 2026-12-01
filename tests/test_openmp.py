"""
Tests for Phase 3: OpenMP implementation must reproduce the sequential result EXACTLY.
Run from the project root:   pytest -q
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, make_dataset, run_seq, SEQ  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
from reference_mi import compare, reference_scores           # noqa: E402
from prepare_data import read_gene_major, read_labels         # noqa: E402

OMP = os.path.join(ROOT, "bin", "mi_omp")


def run_omp(proc, tmp_path, threads=2, schedule="static", chunk=0, k=10, bins=10, reps=2,
            scale=1, tag=None):
    tag = tag or "omp_%s_%d_%d_%d" % (schedule, chunk, threads, scale)
    prefix = str(tmp_path / tag)
    r = subprocess.run([OMP, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                        "--genes", proc + "/genes.txt", "--k", str(k), "--bins", str(bins),
                        "--reps", str(reps), "--threads", str(threads), "--schedule", schedule,
                        "--chunk", str(chunk), "--scale", str(scale), "--out", prefix],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    scores = pd.read_csv(prefix + "_scores.csv") if scale == 1 else None
    return scores, pd.read_csv(prefix + "_topk.csv"), r.stdout


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    # 61 genes: prime, so it is NOT evenly divisible by 2, 3, 4, 7 ...
    tmp = tmp_path_factory.mktemp("omp")
    return tmp, make_dataset(tmp, n=100, g=61, duplicate_pairs=((0, 30), (1, 40)),
                             constant_genes=(20, 21))


@pytest.mark.parametrize("threads", [1, 2, 3, 4, 7])
def test_scores_identical_to_sequential(dataset, threads):
    tmp, proc = dataset
    seq, seq_top, _ = run_seq(proc, tmp, k=15, tag="seq_ref")
    omp, omp_top, _ = run_omp(proc, tmp, threads=threads, k=15)
    # exact: same arithmetic in the same order for each gene -> same bits
    assert seq["mi_nats"].equals(omp["mi_nats"])
    assert seq["gene_id"].equals(omp["gene_id"])
    assert seq_top.equals(omp_top)


@pytest.mark.parametrize("schedule,chunk", [("static", 0), ("static", 5), ("dynamic", 1),
                                            ("dynamic", 8), ("guided", 0)])
def test_every_schedule_gives_same_result(dataset, schedule, chunk):
    tmp, proc = dataset
    seq, seq_top, _ = run_seq(proc, tmp, k=15, tag="seq_ref")
    omp, omp_top, _ = run_omp(proc, tmp, threads=3, schedule=schedule, chunk=chunk, k=15)
    assert seq["mi_nats"].equals(omp["mi_nats"])
    assert seq_top.equals(omp_top)


def test_no_gene_lost_or_duplicated(dataset):
    tmp, proc = dataset
    omp, topk, _ = run_omp(proc, tmp, threads=4, k=1000)
    assert omp["gene_index"].tolist() == list(range(61))
    assert sorted(topk["gene_index"]) == list(range(61))          # K > genes is clamped
    assert topk["gene_index"].is_unique


def test_thread_count_reported_is_the_one_used(dataset):
    tmp, proc = dataset
    _, _, out = run_omp(proc, tmp, threads=3, reps=2)
    results = [l for l in out.splitlines() if l.startswith("RESULT,openmp")]
    assert len(results) == 2 and all("threads=3," in l for l in results)


def test_unknown_schedule_and_bad_args_rejected(dataset):
    tmp, proc = dataset
    bad = subprocess.run([OMP, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                          "--genes", proc + "/genes.txt", "--schedule", "banana"],
                         capture_output=True, text=True)
    assert bad.returncode != 0
    bad2 = subprocess.run([OMP, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                           "--genes", proc + "/genes.txt", "--reps", "0"],
                          capture_output=True, text=True)
    assert bad2.returncode != 0


def test_scaled_synthetic_workload_matches_sequential_scaled(dataset):
    tmp, proc = dataset
    prefix = str(tmp / "seq_scale3")
    r = subprocess.run([SEQ, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                        "--genes", proc + "/genes.txt", "--k", "20", "--reps", "1",
                        "--scale", "3", "--out", prefix], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    seq_top = pd.read_csv(prefix + "_topk.csv")
    _, omp_top, omp_out = run_omp(proc, tmp, threads=4, k=20, reps=1, scale=3)
    assert "scale=3" in r.stdout and "scale=3" in omp_out      # clearly flagged as synthetic
    assert seq_top.equals(omp_top)
    # 3 exact copies of every gene -> the top rows are exact ties; they must appear in
    # (score DESC, gene index ASC) order, i.e. original copy first.
    assert (seq_top["mi_nats"].diff().dropna() <= 0).all()
    tied = seq_top[seq_top["mi_nats"] == seq_top["mi_nats"].iloc[0]]["gene_index"].tolist()
    assert tied == sorted(tied) and len(tied) >= 3
    assert not os.path.exists(prefix + "_scores.csv")           # no full score file when scaled


def test_near_ties_do_not_fail_the_independent_reference_check(tmp_path):
    """Mirrored genes (-x) have mathematically equal MI but can differ in the last bit; the
    C code and scikit-learn may then order them differently. The tolerance-aware comparison
    must accept that, while the strict comparison is reserved for C-vs-C."""
    rng = np.random.default_rng(3)
    n, g = 400, 300
    cls = np.arange(n) % 5
    X = rng.gamma(2, 1.5, size=(n, g))
    for j in range(40):
        X[:, j] += cls * rng.uniform(0.2, 2)
    X[:, 150:] = -X[:, :150]
    ids = ["s%d" % i for i in range(n)]
    from prepare_data import prepare
    proc = str(tmp_path / "p")
    prepare(pd.DataFrame(X, index=ids, columns=["gene_%d" % j for j in range(g)]),
            pd.Series(np.array(["BRCA", "COAD", "KIRC", "LUAD", "PRAD"])[cls], index=ids), proc)
    seq, _, _ = run_seq(proc, tmp_path, k=50, tag="tie_seq")
    Xm, _, _ = read_gene_major(proc + "/train_X.bin")
    y = read_labels(proc + "/train_y.bin")
    diff, exact, equiv, n_diff = compare(seq["mi_nats"].to_numpy(), reference_scores(Xm, y, 10), 1e-9)
    assert diff < 1e-9 and equiv                      # equivalent within tolerance
    omp, _, _ = run_omp(proc, tmp_path, threads=4, k=50, tag="tie_omp")
    assert seq["mi_nats"].equals(omp["mi_nats"])      # C vs C: still exactly identical
