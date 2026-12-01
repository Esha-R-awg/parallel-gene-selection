"""
Tests for Phase 4: the MPI implementation must reproduce the sequential result EXACTLY,
for any number of processes (even when genes do not divide evenly, or processes > genes).
Run from the project root:   pytest -q
Skipped automatically if Open MPI (mpirun/mpicc) is not installed.
"""
import os
import shutil
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, SEQ, make_dataset, run_seq  # noqa: E402

MPI_BIN = os.path.join(ROOT, "bin", "mi_mpi")

pytestmark = pytest.mark.skipif(shutil.which("mpirun") is None or not os.path.exists(MPI_BIN),
                                reason="Open MPI not installed / bin/mi_mpi not built")


def mpi_env():
    env = dict(os.environ)
    if os.geteuid() == 0:               # containers / CI running as root
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
        env.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
        env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    return env


def run_mpi(proc, tmp_path, np_=2, dist="replicate", k=10, bins=10, reps=2, scale=1, tag=None,
            expect_ok=True):
    tag = tag or "mpi_%s_%d_%d" % (dist, np_, scale)
    prefix = str(tmp_path / tag)
    cmd = ["mpirun", "--oversubscribe"]
    if os.geteuid() == 0:
        cmd.append("--allow-run-as-root")
    cmd += ["-np", str(np_), MPI_BIN, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
            "--genes", proc + "/genes.txt", "--k", str(k), "--bins", str(bins), "--reps", str(reps),
            "--dist", dist, "--scale", str(scale), "--out", prefix]
    r = subprocess.run(cmd, capture_output=True, text=True, env=mpi_env(), timeout=120)
    if not expect_ok:
        return r
    assert r.returncode == 0, r.stderr + r.stdout
    scores = pd.read_csv(prefix + "_scores.csv") if scale == 1 else None
    return scores, pd.read_csv(prefix + "_topk.csv"), r.stdout


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mpi")
    # 61 genes (prime): never divides evenly; has exact ties and constant genes
    return tmp, make_dataset(tmp, n=100, g=61, duplicate_pairs=((0, 30), (1, 40)),
                             constant_genes=(20, 21))


@pytest.mark.parametrize("dist", ["replicate", "scatter"])
@pytest.mark.parametrize("np_", [1, 2, 3, 4, 7])
def test_scores_identical_to_sequential(dataset, np_, dist):
    tmp, proc = dataset
    seq, seq_top, _ = run_seq(proc, tmp, k=15, tag="seq_ref")
    mpi, mpi_top, _ = run_mpi(proc, tmp, np_=np_, dist=dist, k=15)
    assert seq["mi_nats"].equals(mpi["mi_nats"])      # bit-for-bit
    assert seq["gene_id"].equals(mpi["gene_id"])
    assert seq_top.equals(mpi_top)


@pytest.mark.parametrize("dist", ["replicate", "scatter"])
def test_more_processes_than_genes(tmp_path, dist):
    proc = make_dataset(tmp_path, n=60, g=5)          # 5 genes, 7 processes -> two get 0 genes
    seq, seq_top, _ = run_seq(proc, tmp_path, k=3, tag="seq_small")
    mpi, mpi_top, out = run_mpi(proc, tmp_path, np_=7, dist=dist, k=3)
    assert seq["mi_nats"].equals(mpi["mi_nats"]) and seq_top.equals(mpi_top)
    assert "genes_per_process=0..1" in out


def test_no_gene_lost_or_duplicated_and_k_clamped(dataset):
    tmp, proc = dataset
    mpi, topk, _ = run_mpi(proc, tmp, np_=4, k=1000)
    assert mpi["gene_index"].tolist() == list(range(61))
    assert sorted(topk["gene_index"]) == list(range(61)) and topk["gene_index"].is_unique


def test_ties_use_gene_index_order(dataset):
    tmp, proc = dataset
    _, topk, _ = run_mpi(proc, tmp, np_=3, dist="scatter", k=61)
    ranks = dict(zip(topk["gene_index"], topk["rank"]))
    assert ranks[0] < ranks[30] and ranks[1] < ranks[40]


def test_result_lines_and_host_report(dataset):
    tmp, proc = dataset
    _, _, out = run_mpi(proc, tmp, np_=3, reps=4)
    results = [l for l in out.splitlines() if l.startswith("RESULT,mpi")]
    assert len(results) == 4 and all("procs=3," in l and "gather_s=" in l for l in results)
    hosts = [l for l in out.splitlines() if l.startswith("INFO,hosts=")][0]
    assert hosts.rstrip().endswith(":3")              # all 3 processes on one machine here


def test_scatter_reports_communication_time(dataset):
    tmp, proc = dataset
    _, _, out_rep = run_mpi(proc, tmp, np_=3, dist="replicate")
    _, _, out_sc = run_mpi(proc, tmp, np_=3, dist="scatter")
    assert "scatter_s=0.000000" in out_rep
    assert "scatter_s=0.000000" not in out_sc


@pytest.mark.parametrize("dist", ["replicate", "scatter"])
def test_scaled_workload_matches_sequential_scaled(dataset, dist):
    tmp, proc = dataset
    prefix = str(tmp / "seq_scale3")
    r = subprocess.run([SEQ, "--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin",
                        "--genes", proc + "/genes.txt", "--k", "20", "--reps", "1",
                        "--scale", "3", "--out", prefix], capture_output=True, text=True)
    assert r.returncode == 0
    seq_top = pd.read_csv(prefix + "_topk.csv")
    _, mpi_top, out = run_mpi(proc, tmp, np_=4, dist=dist, k=20, reps=1, scale=3)
    assert "scale=3" in out and seq_top.equals(mpi_top)


def test_invalid_arguments_are_rejected(dataset):
    tmp, proc = dataset
    assert run_mpi(proc, tmp, np_=2, dist="banana", expect_ok=False).returncode != 0
    assert run_mpi(proc, tmp, np_=2, reps=0, expect_ok=False).returncode != 0
    missing = run_mpi("/nonexistent", tmp, np_=2, expect_ok=False)
    assert missing.returncode != 0
