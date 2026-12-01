"""
Tests for Phase 7: the Streamlit dashboard shows ACTUAL result files and copes with missing ones.
Pages are executed headlessly with streamlit.testing.v1.AppTest.
Run from the project root:   pytest -q
"""
import os
import subprocess
import sys

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, make_dataset  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
sys.path.insert(0, os.path.join(ROOT, "app"))
import benchmark_runner as br   # noqa: E402
import train_model              # noqa: E402

APP = os.path.join(ROOT, "app")
MAIN = os.path.join(APP, "streamlit_app.py")
PAGES = sorted(os.path.join(APP, "pages", p) for p in os.listdir(os.path.join(APP, "pages")) if p.endswith(".py"))
ALL_PAGES = [MAIN] + PAGES


def run_page(path, timeout=90):
    return AppTest.from_file(path, default_timeout=timeout).run()


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A complete, REAL results folder produced by the actual programs on a small dataset."""
    tmp = tmp_path_factory.mktemp("dash")
    mp = pytest.MonkeyPatch()
    mp.setenv("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    proc = make_dataset(tmp, n=150, g=200)
    res = tmp / "results"
    for d in ("benchmarks", "classification", "selected_genes"):
        (res / d).mkdir(parents=True)
    common = ["--x", proc + "/train_X.bin", "--y", proc + "/train_y.bin", "--genes", proc + "/genes.txt",
              "--k", "10", "--reps", "2"]
    subprocess.run([os.path.join(ROOT, "bin", "mi_seq")] + common + ["--out", str(res / "selected_genes" / "seq")],
                   check=True, capture_output=True)
    subprocess.run([os.path.join(ROOT, "bin", "mi_omp")] + common + ["--threads", "2", "--out",
                    str(res / "selected_genes" / "omp_t2")], check=True, capture_output=True)
    assert train_model.main(["--laptop-id", "lapA", "--data-dir", proc, "--scores",
                             str(res / "selected_genes" / "seq_scores.csv"), "--k-list", "5,20,100",
                             "--out-dir", str(res / "classification"), "--genes-dir", str(res / "selected_genes"),
                             "--n-estimators", "30"]) == 0
    assert br.main(["--laptop-id", "lapA", "--data-dir", proc, "--out-dir", str(res / "benchmarks"),
                    "--threads", "1,2", "--procs", "1,2", "--repeats", "2", "--dists", "replicate",
                    "--synthetic-scales", "2", "--no-bind", "--mpi-extra=--oversubscribe",
                    "--allow-oversubscribe", "--k", "10"]) == 0
    mp.setenv("GENE_RESULTS_DIR", str(res))
    mp.setenv("GENE_DATA_DIR", proc)
    yield res
    mp.undo()


@pytest.mark.parametrize("page", ALL_PAGES, ids=lambda p: os.path.basename(p))
def test_every_page_runs_without_errors_when_results_exist(results, page):
    at = run_page(page)
    assert not at.exception, [e.value for e in at.exception]


def test_overview_shows_dataset_numbers_from_the_files(results):
    at = run_page(MAIN)
    values = {m.label: m.value for m in at.metric}
    assert values["Samples (total)"] == "150" and values["Gene features"] == "200"
    assert values["Test samples"] == "30" and values["Training samples"] == "120"


def test_performance_page_numbers_match_the_csv(results):
    summ = pd.read_csv(results / "benchmarks" / "benchmark_lapA.csv")
    seq_min = summ[(summ["implementation"] == "sequential") & (summ["workload"] == "real")][
        "selection_runtime_seconds"].min()
    expected = "%.1f ms" % (seq_min * 1000) if seq_min < 1 else "%.2f s" % seq_min
    at = run_page(os.path.join(APP, "pages", "1_HPC_Performance.py"))
    seq = [m for m in at.metric if m.label == "Sequential runtime"]
    assert seq and seq[0].value == expected


def test_classification_page_numbers_match_the_csv(results):
    c = pd.read_csv(results / "classification" / "classification_lapA.csv").sort_values("selected_gene_count")
    k = c["selected_gene_count"].tolist()[min(2, len(c) - 1)]
    at = run_page(os.path.join(APP, "pages", "3_Cancer_Classification.py"))
    acc = [m for m in at.metric if m.label == "Accuracy"][0].value
    assert acc == "%.4f" % c[c["selected_gene_count"] == k]["accuracy"].iloc[0]
    # choose another K in the sidebar: the page updates and still has no errors
    at.sidebar.selectbox[1].select(c["selected_gene_count"].tolist()[0]).run()
    assert not at.exception
    acc2 = [m for m in at.metric if m.label == "Accuracy"][0].value
    assert acc2 == "%.4f" % c.iloc[0]["accuracy"]


def test_gene_page_confirms_implementations_agree(results):
    at = run_page(os.path.join(APP, "pages", "2_Gene_Selection.py"))
    assert not at.exception
    tables = [d.value for d in at.dataframe if "scores identical (bit-for-bit)" in d.value.columns]
    assert tables and tables[0]["scores identical (bit-for-bit)"].all()


def test_export_summary_text_is_built_from_the_data(results):
    import common as C
    raw = C.load_benchmarks()
    text = C.build_summary(raw, C.load_summary(raw), C.load_classification()[0], C.load_hardware(), C.dataset_info())
    assert "lapA" in text and "Limitations" in text and "NOT a clinically validated" in text
    assert "K=5 acc" in text and "samples: 150" in text
    assert "synthetic" in text.lower()


# ----------------------------------------------------------------------------- missing files
@pytest.fixture
def empty_results(tmp_path, monkeypatch):
    monkeypatch.setenv("GENE_RESULTS_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("GENE_DATA_DIR", str(tmp_path / "nodata"))


@pytest.mark.parametrize("page", ALL_PAGES, ids=lambda p: os.path.basename(p))
def test_every_page_shows_an_empty_state_instead_of_crashing(empty_results, page):
    at = run_page(page)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.info) >= 1                 # a clear explanation, not a blank page or fake numbers
    assert len(at.metric) == 0               # no invented values


def test_corrupt_result_file_does_not_crash_the_dashboard(results, tmp_path, monkeypatch):
    import shutil
    res = tmp_path / "res"
    shutil.copytree(results, res)
    (res / "benchmarks" / "benchmark_broken.csv").write_text("this,is\nnot,a,valid,benchmark\n\x00")
    monkeypatch.setenv("GENE_RESULTS_DIR", str(res))
    at = run_page(os.path.join(APP, "pages", "1_HPC_Performance.py"))
    assert not at.exception


def test_dashboard_warns_about_a_noisy_baseline(results, tmp_path, monkeypatch):
    import shutil
    res = tmp_path / "res"
    shutil.copytree(results, res)
    b = pd.read_csv(res / "benchmarks" / "benchmark_lapA.csv")
    b["laptop_id"] = "noisyLap"
    seq = (b["implementation"] == "sequential") & (b["workload"] == "real")
    idx = b[seq].index
    b.loc[idx[0], "selection_runtime_seconds"] = b.loc[idx[0], "selection_runtime_seconds"] * 3
    b.to_csv(res / "benchmarks" / "benchmark_noisyLap.csv", index=False)
    monkeypatch.setenv("GENE_RESULTS_DIR", str(res))
    at = run_page(os.path.join(APP, "pages", "1_HPC_Performance.py"))
    assert not at.exception
    assert any("noisyLap" in w.value and "sequential baseline" in w.value for w in at.warning)
    at2 = run_page(os.path.join(APP, "pages", "4_Experiment_Comparison.py"))
    assert not at2.exception and any("noisy" in w.value for w in at2.warning)
