"""Tests for scripts/import_results.py (installing a teammate's results zip)."""
import json
import os
import sys
import zipfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))
import import_results as ir        # noqa: E402
from benchmark_runner import COLUMNS  # noqa: E402


def make_zip(tmp_path, laptop="lapX", wrapper="results_to_send_lapX", seq_times=(0.10, 0.10, 0.10),
             correctness=True, mpi_version="unavailable", with_classification=True):
    rows = []
    for impl, workers, times in (("sequential", 1, seq_times), ("openmp", 2, (0.06, 0.06, 0.06))):
        for rep, t in enumerate(times, 1):
            r = {c: "" for c in COLUMNS}
            r.update({"experiment_id": "%s_20260101_000000" % laptop, "timestamp": "2026-01-01T00:00:00",
                      "laptop_id": laptop, "cpu_model": "Test CPU", "physical_cores": "4", "logical_processors": "8",
                      "ram_gb": "7.6", "operating_system": "Ubuntu [WSL2]", "compiler_version": "gcc",
                      "mpi_version": mpi_version, "implementation": impl,
                      "thread_count": str(workers if impl == "openmp" else 1), "process_count": "1",
                      "sample_count": "640", "gene_count": "20531", "selected_gene_count": "100", "repetition": str(rep),
                      "selection_runtime_seconds": str(t), "end_to_end_runtime_seconds": str(t + 1),
                      "peak_memory_mb": "50", "cpu_utilization_percent": "100", "correctness_passed": str(correctness),
                      "workload": "real", "distribution": "n/a", "schedule": "static" if impl == "openmp" else "n/a",
                      "binding": "none"})
            rows.append(r)
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "src" / wrapper / "results"
    (src / "benchmarks").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(src / "benchmarks" / ("benchmark_%s.csv" % laptop), index=False)
    with open(src / "benchmarks" / ("hardware_%s.json" % laptop), "w") as f:
        json.dump({"laptop_id": laptop, "cpu_model": "Test CPU", "physical_cores": 4, "logical_processors": 8,
                   "ram_gb": 7.6, "operating_system": "Ubuntu [WSL2]", "mpi_version": mpi_version}, f)
    if with_classification:
        (src / "classification").mkdir()
        for n in ir.CLASSIFICATION_FILES:
            pd.DataFrame({"experiment_id": ["ml_%s_1" % laptop], "laptop_id": [laptop], "x": [1]}).to_csv(
                src / "classification" / ("%s_%s.csv" % (n, laptop)), index=False)
    zpath = tmp_path / ("results_to_send_%s.zip" % laptop)
    with zipfile.ZipFile(zpath, "w") as z:
        for dirpath, _, files in os.walk(tmp_path / "src"):
            for fn in files:
                full = os.path.join(dirpath, fn)
                z.write(full, os.path.relpath(full, tmp_path / "src"))
    return str(zpath)


def run(zip_path, results, **kw):
    lines = []
    new = ir.import_zip(zip_path, str(results), out=lines.append, **kw)
    return new, "\n".join(lines)


def test_imports_a_zip_with_a_wrapper_folder(tmp_path):
    res = tmp_path / "results"
    new, text = run(make_zip(tmp_path), res)
    assert new == "lapX"
    for f in ("benchmarks/benchmark_lapX.csv", "benchmarks/summary_lapX.csv", "benchmarks/hardware_lapX.json",
              "classification/classification_lapX.csv", "classification/per_class_lapX.csv",
              "classification/confusion_lapX.csv"):
        assert (res / f).exists(), f
    assert "Installed 6 files" in text and "Test CPU" in text


def test_n_a_and_empty_cells_survive_unchanged(tmp_path):
    res = tmp_path / "results"
    run(make_zip(tmp_path), res)
    df = pd.read_csv(res / "benchmarks" / "benchmark_lapX.csv", keep_default_na=False)
    assert set(df["distribution"]) == {"n/a"} and (df["gather_seconds"] == "").all()


def test_rename_and_metadata_fixes_apply_everywhere(tmp_path):
    res = tmp_path / "results"
    new, text = run(make_zip(tmp_path), res, new_id="probook", ram_gb=16.0, mpi_version="mpirun (Open MPI) 5.0.7")
    assert new == "probook"
    b = pd.read_csv(res / "benchmarks" / "benchmark_probook.csv", keep_default_na=False)
    assert set(b["laptop_id"]) == {"probook"} and set(b["ram_gb"].astype(float)) == {16.0}
    assert set(b["mpi_version"]) == {"mpirun (Open MPI) 5.0.7"} and b["experiment_id"].str.startswith("probook_").all()
    hw = json.load(open(res / "benchmarks" / "hardware_probook.json"))
    assert hw["laptop_id"] == "probook" and hw["ram_gb"] == 16.0 and "5.0.7" in hw["mpi_version"]
    c = pd.read_csv(res / "classification" / "confusion_probook.csv")
    assert set(c["laptop_id"]) == {"probook"} and c["experiment_id"].str.startswith("ml_probook").all()
    assert not any("lapX" in open(os.path.join(d, f)).read() for d, _, fs in os.walk(res) for f in fs)
    assert "NOTE" not in text                       # metadata fixed, so no reminders


def test_reminders_when_metadata_is_missing(tmp_path):
    _, text = run(make_zip(tmp_path), tmp_path / "results")
    assert "MPI version is not recorded" in text and "only what WSL2 can see" in text


def test_noisy_baseline_is_reported(tmp_path):
    _, text = run(make_zip(tmp_path / "noisy", seq_times=(0.10, 0.19, 0.12)), tmp_path / "results_noisy")
    assert "WARNING" in text and "sequential baseline varied by 90%" in text
    _, quiet = run(make_zip(tmp_path / "quiet", seq_times=(0.100, 0.101, 0.102)), tmp_path / "results_quiet")
    assert "sequential baseline varied" not in quiet


def test_failed_correctness_is_refused(tmp_path):
    with pytest.raises(ir.ImportError_, match="correctness"):
        run(make_zip(tmp_path, correctness=False), tmp_path / "results")


def test_existing_files_are_not_overwritten_without_flag(tmp_path):
    res = tmp_path / "results"
    z = make_zip(tmp_path)
    run(z, res)
    with pytest.raises(ir.ImportError_, match="already exist"):
        run(z, res)
    run(z, res, overwrite=True)


def test_dry_run_writes_nothing(tmp_path):
    res = tmp_path / "results"
    _, text = run(make_zip(tmp_path), res, dry_run=True)
    assert not res.exists() and "Dry run" in text


def test_not_a_results_zip_and_unsafe_zip(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("readme.txt", "hello")
    with pytest.raises(ir.ImportError_, match="benchmarks"):
        run(str(bad), tmp_path / "r")
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../outside.txt", "x")
    with pytest.raises(ir.ImportError_, match="unsafe"):
        run(str(evil), tmp_path / "r")


def test_invalid_new_id_is_refused(tmp_path):
    with pytest.raises(ir.ImportError_, match="letters, digits"):
        run(make_zip(tmp_path), tmp_path / "r", new_id="bad id/../x")
