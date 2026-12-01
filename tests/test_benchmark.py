"""
Tests for Phase 6 tooling: hardware info, speedup/efficiency maths, benchmark runner.
Run from the project root:   pytest -q
"""
import os
import shutil
import stat
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, make_dataset  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
import benchmark_runner as br                    # noqa: E402
from analysis import karp_flatt, summarize       # noqa: E402
from hw_info import collect                      # noqa: E402

HAVE_MPI = shutil.which("mpirun") is not None and os.path.exists(os.path.join(ROOT, "bin", "mi_mpi"))

SPEC_COLUMNS = ("experiment_id timestamp laptop_id cpu_model physical_cores logical_processors ram_gb "
                "operating_system compiler_version mpi_version implementation thread_count process_count "
                "sample_count gene_count selected_gene_count repetition selection_runtime_seconds "
                "end_to_end_runtime_seconds peak_memory_mb cpu_utilization_percent "
                "correctness_passed").split()


# ----------------------------------------------------------------------------- small units
def test_parse_output_reads_info_and_result_lines():
    text = ("INFO,impl=mpi,genes=100,samples=40,classes=5,bins=10,k=5,scale=1,procs=2,dist=scatter\n"
            "INFO,hosts=HP:2\n"
            "RESULT,mpi,threads=1,procs=2,rep=1,score_s=0.5,rank_s=0.1,selection_s=0.7,gather_s=0.1,score_min_s=0.4\n"
            "INFO,load_s=0.2,scatter_s=0.03,peak_rss_mb_max=70.0,peak_rss_mb_sum=140.0,topk_rows_written=5\n")
    info, results = br.parse_output(text)
    assert info["genes"] == "100" and info["peak_rss_mb_sum"] == "140.0" and info["hosts"] == "HP:2"
    assert len(results) == 1 and results[0]["selection_s"] == "0.7" and results[0]["impl"] == "mpi"


def test_default_worker_counts():
    assert br.default_workers(1) == [1]
    assert br.default_workers(12) == [1, 2, 4, 8, 12]
    assert br.default_workers(24) == [1, 2, 4, 8, 16, 24]


def test_same_files(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_text("x"); b.write_text("x"); c.write_text("y")
    assert br.same_files(str(a), str(b)) and not br.same_files(str(a), str(c))
    assert not br.same_files(str(a), str(tmp_path / "missing"))


def test_hardware_info_is_read_not_invented():
    hw = collect("unit_test", "plugged in")
    assert hw["laptop_id"] == "unit_test" and hw["power_and_execution_notes"] == "plugged in"
    assert hw["logical_processors"] == os.cpu_count()
    assert 1 <= hw["physical_cores"] <= hw["logical_processors"]
    assert hw["cpu_model"] and hw["operating_system"] and "gcc" in hw["compiler_version"].lower()
    assert collect("x")["power_and_execution_notes"] == "not recorded"


# ----------------------------------------------------------------------------- analysis maths
def _rows(laptop, impl, workers, times, workload="real", dist=None, ok=True):
    rows = []
    for rep, t in enumerate(times, 1):
        rows.append({"laptop_id": laptop, "workload": workload, "implementation": impl,
                     "distribution": dist, "thread_count": workers if impl == "openmp" else 1,
                     "process_count": workers if impl == "mpi" else 1,
                     "selection_runtime_seconds": t, "end_to_end_runtime_seconds": t + 1.0,
                     "peak_memory_mb": 50.0, "cpu_utilization_percent": 100.0 * workers,
                     "correctness_passed": ok, "repetition": rep})
    return rows


def test_speedup_and_efficiency_use_the_minimum_and_the_same_laptop():
    rows = (_rows("A", "sequential", 1, [0.12, 0.10, 0.11]) +
            _rows("A", "openmp", 4, [0.04, 0.05, 0.045]) +
            _rows("B", "sequential", 1, [0.20, 0.22]) +
            _rows("B", "openmp", 4, [0.10, 0.11]))
    s = summarize(pd.DataFrame(rows)).set_index(["laptop_id", "implementation", "workers"])
    assert s.loc[("A", "sequential", 1), "speedup"] == pytest.approx(1.0)
    assert s.loc[("A", "openmp", 4), "speedup"] == pytest.approx(0.10 / 0.04)          # min / min
    assert s.loc[("A", "openmp", 4), "efficiency_percent"] == pytest.approx(100 * 2.5 / 4)
    assert s.loc[("B", "openmp", 4), "speedup"] == pytest.approx(0.20 / 0.10)          # own baseline
    assert s.loc[("A", "openmp", 4), "spread_s"] == pytest.approx(0.01)


def test_slower_than_sequential_is_reported_honestly_and_failed_rows_ignored():
    rows = (_rows("A", "sequential", 1, [0.10, 0.10]) +
            _rows("A", "mpi", 2, [0.20, 0.25], dist="scatter") +          # slower than sequential
            _rows("A", "openmp", 2, [0.01, 0.01], ok=False))               # failed correctness
    s = summarize(pd.DataFrame(rows))
    mpi = s[s["implementation"] == "mpi"].iloc[0]
    assert mpi["speedup"] == pytest.approx(0.5) and mpi["speedup"] < 1
    assert "openmp" not in set(s["implementation"])                        # excluded entirely


def test_synthetic_workload_has_its_own_baseline():
    rows = (_rows("A", "sequential", 1, [0.1]) + _rows("A", "openmp", 2, [0.05]) +
            _rows("A", "sequential", 1, [1.0], workload="synthetic_x10") +
            _rows("A", "openmp", 2, [0.4], workload="synthetic_x10"))
    s = summarize(pd.DataFrame(rows)).set_index(["workload", "implementation"])
    assert s.loc[("real", "openmp"), "speedup"] == pytest.approx(2.0)
    assert s.loc[("synthetic_x10", "openmp"), "speedup"] == pytest.approx(2.5)


def test_karp_flatt():
    assert karp_flatt(2.0, 2) == pytest.approx(0.0)       # perfect scaling: no serial fraction
    assert karp_flatt(1.0, 2) == pytest.approx(1.0)       # no speedup: fully serial
    assert np.isnan(karp_flatt(1.5, 1))


# ----------------------------------------------------------------------------- the runner itself
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bench")
    return tmp, make_dataset(tmp, n=100, g=300)


def runner_args(proc, out, laptop="unit_laptop", extra=()):
    return ["--laptop-id", laptop, "--data-dir", proc, "--out-dir", str(out), "--threads", "1,2",
            "--procs", "1,2", "--repeats", "2", "--dists", "replicate,scatter",
            "--synthetic-scales", "2", "--no-bind", "--mpi-extra=--oversubscribe",
            "--allow-oversubscribe", "--k", "10"] + list(extra)


def test_runner_end_to_end(tiny, tmp_path, monkeypatch):
    _, proc = tiny
    monkeypatch.setenv("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    assert br.main(runner_args(proc, tmp_path)) == 0
    df = pd.read_csv(tmp_path / "benchmark_unit_laptop.csv")
    assert set(SPEC_COLUMNS) <= set(df.columns)
    assert df["correctness_passed"].all()
    assert set(df["workload"]) == {"real", "synthetic_x2"}
    assert df["sample_count"].eq(80).all()                                   # 80 training samples
    assert df.loc[df["workload"] == "real", "gene_count"].eq(300).all()
    assert df.loc[df["workload"] == "synthetic_x2", "gene_count"].eq(600).all()
    assert (df["selection_runtime_seconds"] > 0).all()
    assert (df["end_to_end_runtime_seconds"] >= df["selection_runtime_seconds"]).all()
    assert df["repetition"].max() == 2
    n_real = 1 + 2 + (4 if HAVE_MPI else 0)             # seq + 2 omp + (2 procs x 2 dists)
    n_syn = 1 + 2 + (2 if HAVE_MPI else 0)              # synthetic: MPI uses scatter only
    assert len(df) == (n_real + n_syn) * 2
    if HAVE_MPI:
        syn_mpi = df[(df["workload"] == "synthetic_x2") & (df["implementation"] == "mpi")]
        assert set(syn_mpi["distribution"]) == {"scatter"}
    summary = pd.read_csv(tmp_path / "summary_unit_laptop.csv")
    seq = summary[summary["implementation"] == "sequential"]
    assert seq["speedup"].eq(1.0).all()
    assert (tmp_path / "hardware_unit_laptop.json").exists()


def test_previous_results_are_archived_not_overwritten(tiny, tmp_path, monkeypatch):
    _, proc = tiny
    monkeypatch.setenv("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    args = ["--laptop-id", "arch", "--data-dir", proc, "--out-dir", str(tmp_path), "--threads", "1",
            "--procs", "1", "--repeats", "1", "--synthetic-scales", "none", "--no-bind",
            "--mpi-extra=--oversubscribe", "--allow-oversubscribe", "--dists", "replicate"]
    assert br.main(args) == 0
    assert br.main(args) == 0
    assert len(os.listdir(tmp_path / "archive")) == 1


def test_wrong_program_is_not_timed_and_run_fails(tiny, tmp_path, monkeypatch):
    """A fake 'OpenMP' program that corrupts its output must be caught by the correctness check."""
    _, proc = tiny
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    os.symlink(os.path.join(ROOT, "bin", "mi_seq"), fake_bin / "mi_seq")
    fake = fake_bin / "mi_omp"
    fake.write_text("#!/usr/bin/env python3\n"
                    "import subprocess, sys\n"
                    "r = subprocess.run([%r] + sys.argv[1:], capture_output=True, text=True)\n"
                    "sys.stdout.write(r.stdout)\n"
                    "prefix = sys.argv[sys.argv.index('--out') + 1]\n"
                    "open(prefix + '_topk.csv', 'a').write('999,999,corrupted,0\\n')\n"
                    % os.path.join(ROOT, "bin", "mi_seq"))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    args = ["--laptop-id", "bad", "--data-dir", proc, "--out-dir", str(tmp_path / "o"), "--bin-dir",
            str(fake_bin), "--threads", "1", "--procs", "1", "--repeats", "2", "--synthetic-scales",
            "none", "--no-bind", "--allow-oversubscribe"]
    assert br.main(args) == 1                                       # run reports failure
    df = pd.read_csv(tmp_path / "o" / "benchmark_bad.csv")
    assert "openmp" not in set(df["implementation"])                # the wrong program was never timed
    assert "sequential" in set(df["implementation"])


# ----------------------------------------------------------------------------- noise detection + MPI version
def test_spread_percent_and_noise_warnings():
    from analysis import noise_warnings
    rows = (_rows("quiet", "sequential", 1, [0.100, 0.102, 0.101]) + _rows("quiet", "openmp", 2, [0.050, 0.051]) +
            _rows("noisy", "sequential", 1, [0.10, 0.19, 0.12]) + _rows("noisy", "openmp", 2, [0.05, 0.09]))
    s = summarize(pd.DataFrame(rows)).set_index(["laptop_id", "implementation"])
    assert s.loc[("noisy", "sequential"), "spread_percent"] == pytest.approx(90.0)
    assert s.loc[("quiet", "sequential"), "spread_percent"] == pytest.approx(2.0)
    warns = noise_warnings(summarize(pd.DataFrame(rows)))
    assert any("noisy (real): the sequential baseline varied by 90%" in w for w in warns)
    assert not any(w.startswith("quiet") for w in warns)
    assert any("noisy" in w and "parallel configurations are noisy" in w for w in warns)
    assert noise_warnings(pd.DataFrame()) == []


def test_run_helper_falls_back_to_stderr():
    from hw_info import _run
    assert _run([sys.executable, "-c", "import sys; sys.stderr.write('version 9.9')"]) == "version 9.9"
    assert _run([sys.executable, "-c", "print('on stdout')"]) == "on stdout"


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="Open MPI not installed")
def test_mpi_version_is_read_when_mpi_exists():
    from hw_info import mpi_version
    v = mpi_version()
    assert v and v not in ("unavailable", "not installed")
