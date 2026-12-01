"""
Tests for the mRMR programs: sequential, OpenMP, MPI and hybrid MPI+OpenMP must all give the
SAME genes in the SAME order, and agree with an independent scikit-learn based reference.
Run from the project root:   pytest -q
MPI tests are skipped automatically if Open MPI is not installed.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, make_dataset  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
from prepare_data import read_gene_major, read_labels                  # noqa: E402
from reference_mrmr import fast_mrmr, reference_mrmr                    # noqa: E402

SEQ = os.path.join(ROOT, "bin", "mrmr_seq")
OMP = os.path.join(ROOT, "bin", "mrmr_omp")
MPI_BIN = os.path.join(ROOT, "bin", "mrmr_mpi")
HAVE_MPI = shutil.which("mpirun") is not None and os.path.exists(MPI_BIN)


def mpi_env():
    env = dict(os.environ)
    if os.geteuid() == 0:
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
        env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    return env


def common_args(proc, prefix, k, bins=10, reps=1, scale=1):
    return ["--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin", "--genes", proc + "/genes.txt",
            "--k", str(k), "--bins", str(bins), "--reps", str(reps), "--scale", str(scale), "--out", prefix]


def run(cmd, mpi=False):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=mpi_env() if mpi else None)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def run_seq(proc, tmp_path, k=10, bins=10):
    prefix = str(tmp_path / "mrmr_seq")
    run([SEQ] + common_args(proc, prefix, k, bins))
    return pd.read_csv(prefix + "_topk.csv")


def run_omp(proc, tmp_path, threads, k=10, bins=10, scale=1):
    prefix = str(tmp_path / ("mrmr_omp_%d_%d" % (threads, scale)))
    run([OMP, "--threads", str(threads)] + common_args(proc, prefix, k, bins, scale=scale))
    return pd.read_csv(prefix + "_topk.csv")


def run_mpi(proc, tmp_path, np_, threads=1, k=10, bins=10, scale=1):
    prefix = str(tmp_path / ("mrmr_mpi_%d_%d_%d" % (np_, threads, scale)))
    cmd = ["mpirun", "--oversubscribe"] + (["--allow-run-as-root"] if os.geteuid() == 0 else [])
    cmd += ["-np", str(np_), MPI_BIN, "--threads", str(threads)] + common_args(proc, prefix, k, bins, scale=scale)
    run(cmd, mpi=True)
    return pd.read_csv(prefix + "_topk.csv")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mrmr")
    # 61 genes (prime), with exact duplicates (ties), constant genes and informative genes
    proc = make_dataset(tmp, n=100, g=61, duplicate_pairs=((0, 30), (1, 40)), constant_genes=(20, 21))
    return tmp, proc


def same_result(a, b):
    assert list(a.gene_index) == list(b.gene_index)
    assert np.array_equal(a.mrmr_score.values, b.mrmr_score.values)           # bit-identical
    assert np.array_equal(a.relevance_nats.values, b.relevance_nats.values)


def test_matches_independent_reference(dataset):
    tmp, proc = dataset
    got = run_seq(proc, tmp, k=12)
    X, _, _ = read_gene_major(proc + "/train_X.bin")
    y = read_labels(proc + "/train_y.bin")
    order, scores, rel = reference_mrmr(X, y, 12)
    assert list(got.gene_index) == list(order)
    assert np.allclose(got.mrmr_score.values, scores, atol=1e-9)
    assert np.allclose(got.relevance_nats.values, rel[order], atol=1e-12)
    f_order, f_scores, _ = fast_mrmr(X, y, 12)
    assert list(f_order) == list(order) and np.allclose(f_scores, scores, atol=1e-9)


def test_first_gene_is_most_relevant_and_no_duplicates(dataset):
    tmp, proc = dataset
    got = run_seq(proc, tmp, k=15)
    assert got.gene_index.is_unique and len(got) == 15
    assert got.relevance_nats.iloc[0] == got.relevance_nats.max() or got.relevance_nats.iloc[0] >= got.relevance_nats.iloc[1:].max() - 1e-12
    assert got.mrmr_score.iloc[0] == got.relevance_nats.iloc[0]


def test_redundant_duplicate_gene_is_avoided(dataset):
    """gene 30 is an exact copy of gene 0: once gene 0 is chosen, gene 30 must not follow it directly."""
    tmp, proc = dataset
    got = list(run_seq(proc, tmp, k=20).gene_index)
    if 0 in got and 30 in got:
        assert got.index(30) > got.index(0) + 1


@pytest.mark.parametrize("threads", [1, 2, 3, 4, 7])
def test_openmp_identical_to_sequential(dataset, threads):
    tmp, proc = dataset
    same_result(run_seq(proc, tmp), run_omp(proc, tmp, threads))


@pytest.mark.skipif(not HAVE_MPI, reason="Open MPI not installed / bin/mrmr_mpi not built")
@pytest.mark.parametrize("np_", [1, 2, 3, 4, 7])
def test_mpi_identical_to_sequential(dataset, np_):
    tmp, proc = dataset
    same_result(run_seq(proc, tmp), run_mpi(proc, tmp, np_))


@pytest.mark.skipif(not HAVE_MPI, reason="Open MPI not installed / bin/mrmr_mpi not built")
@pytest.mark.parametrize("np_,threads", [(2, 2), (3, 2), (2, 3)])
def test_hybrid_identical_to_sequential(dataset, np_, threads):
    tmp, proc = dataset
    same_result(run_seq(proc, tmp), run_mpi(proc, tmp, np_, threads))


@pytest.mark.skipif(not HAVE_MPI, reason="Open MPI not installed / bin/mrmr_mpi not built")
def test_more_processes_than_genes(tmp_path):
    proc = make_dataset(tmp_path, n=60, g=5, seed=3)
    same_result(run_seq(proc, tmp_path, k=4), run_mpi(proc, tmp_path, 7, k=4))


def test_k_larger_than_genes_is_clamped(tmp_path):
    proc = make_dataset(tmp_path, n=60, g=6, seed=4)
    got = run_seq(proc, tmp_path, k=50)
    assert len(got) == 6 and sorted(got.gene_index) == list(range(6))


def test_scaled_workload_runs_everywhere(dataset):
    tmp, proc = dataset
    a = run_omp(proc, tmp, 2, scale=3)
    prefix = str(tmp / "mrmr_seq_scale")
    run([SEQ] + common_args(proc, prefix, 10, scale=3))
    b = pd.read_csv(prefix + "_topk.csv")
    same_result(b, a)
    if HAVE_MPI:
        same_result(b, run_mpi(proc, tmp, 3, scale=3))
