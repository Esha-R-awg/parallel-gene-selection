"""
Tests for Phase 5: leakage-safe Random Forest pipeline (train_model.py).
Run from the project root:   pytest -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import CLASSES, ROOT, make_dataset, run_seq  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
import train_model                                                 # noqa: E402
from prepare_data import prepare                                   # noqa: E402


def run_ml(proc, scores, out, k_list="5,20,1000", laptop="t1", extra=()):
    args = ["--laptop-id", laptop, "--data-dir", proc, "--scores", scores,
            "--k-list", k_list, "--out-dir", str(out), "--genes-dir", str(out / "genes"),
            "--n-estimators", "50"] + list(extra)
    assert train_model.main(args) == 0
    return (pd.read_csv(out / ("classification_%s.csv" % laptop)),
            pd.read_csv(out / ("per_class_%s.csv" % laptop)),
            pd.read_csv(out / ("confusion_%s.csv" % laptop)))


@pytest.fixture(scope="module")
def informative(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ml")
    proc = make_dataset(tmp, n=250, g=300)          # first 8 genes carry class information
    run_seq(proc, tmp, k=20, tag="seq")
    return tmp, proc, str(tmp / "seq_scores.csv")


def test_outputs_columns_and_k_clamping(informative, tmp_path):
    _, proc, scores = informative
    main, per_class, cm = run_ml(proc, scores, tmp_path)
    needed = {"experiment_id", "laptop_id", "implementation", "selected_gene_count", "model_name",
              "random_seed", "accuracy", "macro_f1", "macro_precision", "macro_recall",
              "training_runtime_seconds", "prediction_runtime_seconds", "split_configuration"}
    assert needed <= set(main.columns)
    assert main["selected_gene_count"].tolist() == [5, 20, 300]     # 1000 clamped to 300, plus 'all' = 300
    assert main["is_baseline_all_genes"].tolist() == [False, False, True]
    assert main[["accuracy", "macro_f1", "macro_precision", "macro_recall"]].stack().between(0, 1).all()
    assert (tmp_path / "genes" / "selected_sequential_K5.csv").exists()
    assert len(pd.read_csv(tmp_path / "genes" / "selected_sequential_K20.csv")) == 20


def test_selected_genes_file_matches_ranking(informative, tmp_path):
    _, proc, scores = informative
    run_ml(proc, scores, tmp_path, k_list="8")
    sel = pd.read_csv(tmp_path / "genes" / "selected_sequential_K8.csv")
    top = pd.read_csv(scores).sort_values(["mi_nats", "gene_index"], ascending=[False, True]).head(8)
    assert sel["gene_index"].tolist() == top["gene_index"].tolist()
    assert set(sel["gene_index"]) == set(range(8))                   # the informative genes


def test_informative_selection_beats_chance(informative, tmp_path):
    _, proc, scores = informative
    main, _, _ = run_ml(proc, scores, tmp_path, k_list="8")
    assert main.loc[main["selected_gene_count"] == 8, "accuracy"].iloc[0] > 0.7


def test_results_are_reproducible(informative, tmp_path):
    _, proc, scores = informative
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    m1, _, c1 = run_ml(proc, scores, tmp_path / "a")
    m2, _, c2 = run_ml(proc, scores, tmp_path / "b")
    cols = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    assert m1[cols].equals(m2[cols]) and c1["count"].equals(c2["count"])


def test_confusion_and_per_class_are_consistent(informative, tmp_path):
    _, proc, scores = informative
    main, per_class, cm = run_ml(proc, scores, tmp_path, k_list="20")
    n_test = int(main["n_test"].iloc[0])
    for k, g in cm.groupby("selected_gene_count"):
        assert g["count"].sum() == n_test
    for k, g in per_class.groupby("selected_gene_count"):
        assert g["support"].sum() == n_test and sorted(g["class"]) == sorted(CLASSES)
    # accuracy equals trace / total of the confusion matrix
    g = cm[cm["selected_gene_count"] == 20]
    trace = g[g["true_class"] == g["predicted_class"]]["count"].sum()
    assert abs(trace / n_test - main.loc[main["selected_gene_count"] == 20, "accuracy"].iloc[0]) < 1e-12


def test_train_test_overlap_is_rejected(informative, tmp_path):
    tmp, proc, scores = informative
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(proc, bad)
    tr = pd.read_csv(bad / "train_sample_ids.csv")
    te = pd.read_csv(bad / "test_sample_ids.csv")
    pd.concat([tr, te.iloc[:1]]).to_csv(bad / "train_sample_ids.csv", index=False)
    with pytest.raises(ValueError, match="LEAKAGE"):
        run_ml(str(bad), scores, tmp_path / "o")


def test_score_file_for_wrong_gene_count_is_rejected(informative, tmp_path):
    _, proc, scores = informative
    pd.read_csv(scores).head(100).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="one score per gene"):
        run_ml(proc, str(tmp_path / "short.csv"), tmp_path / "o")


def test_gene_selection_never_reads_the_test_split(informative, tmp_path):
    """Delete the test files: selection must still work -> it cannot depend on test data."""
    import shutil
    tmp, proc, scores = informative
    copy = tmp_path / "proc_no_test"
    shutil.copytree(proc, copy)
    os.remove(copy / "test_X.bin"); os.remove(copy / "test_y.bin")
    s, _, _ = run_seq(str(copy), tmp_path, k=5, tag="notest")
    assert s["mi_nats"].equals(pd.read_csv(scores)["mi_nats"])


def test_pure_noise_gives_chance_level_accuracy_so_no_leakage(tmp_path):
    """Sanity check: with random labels a leak-free pipeline must stay near chance (20%), even
    though the 'best-looking' genes were picked from 2000 noise genes.
    NOTE: this alone does not PROVE absence of leakage (in a quick experiment with scikit-learn's MI
    estimator and a Random Forest on random data, selecting on all the data inflated accuracy only slightly). The real guarantees are structural and
    tested separately: selection never reads the test files, and train/test ids never overlap."""
    rng = np.random.default_rng(7)
    n, g = 250, 2000
    ids = ["s%d" % i for i in range(n)]
    X = pd.DataFrame(rng.normal(size=(n, g)), index=ids, columns=["gene_%d" % j for j in range(g)])
    y = pd.Series(np.array(CLASSES)[rng.integers(0, 5, n)], index=ids)
    proc = str(tmp_path / "proc")
    prepare(X, y, proc)
    run_seq(proc, tmp_path, k=20, tag="noise")
    main, _, _ = run_ml(proc, str(tmp_path / "noise_scores.csv"), tmp_path / "o", k_list="20",
                        extra=["--no-baseline-all"])
    assert main["accuracy"].iloc[0] < 0.45
