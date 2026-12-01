"""Tests for the evaluation report: numbers must equal the classification CSVs; pictures must exist."""
import os
import sys

import pandas as pd
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, os.path.dirname(__file__))
from test_sequential import ROOT, make_dataset, run_seq  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "python"))
import evaluation_report as er   # noqa: E402
import train_model               # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def ml(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("evalrep")
    proc = make_dataset(tmp, n=200, g=150)
    run_seq(proc, tmp, k=10, tag="seq")
    out = tmp / "cls"
    assert train_model.main(["--laptop-id", "lapX", "--data-dir", proc, "--scores", str(tmp / "seq_scores.csv"),
                             "--k-list", "5,20", "--out-dir", str(out), "--genes-dir", str(tmp / "g"),
                             "--n-estimators", "30"]) == 0
    return out


def test_report_matches_csv_and_writes_pictures(ml, tmp_path, capsys):
    plots = tmp_path / "plots"
    assert er.main(["--laptop-id", "lapX", "--k", "20", "--classification-dir", str(ml), "--out-dir", str(plots)]) == 0
    text = (plots / "evaluation_report_K20_lapX.txt").read_text()
    main = pd.read_csv(ml / "classification_lapX.csv")
    row = main[main["selected_gene_count"] == 20].iloc[0]
    assert "accuracy" in text and "%.4f" % row["accuracy"] in text and "%.4f" % row["macro_f1"] in text
    for cls in ("BRCA", "COAD", "KIRC", "LUAD", "PRAD"):
        assert cls in text
    assert "not a clinically validated" in text
    for name in ("confusion_K20_lapX.png", "per_class_K20_lapX.png", "metrics_vs_K_lapX.png"):
        data = (plots / name).read_bytes()
        assert data.startswith(PNG) and len(data) > 5000


def test_weighted_average_is_support_weighted(ml, tmp_path):
    pc = pd.read_csv(ml / "per_class_lapX.csv")
    pc = pc[pc["selected_gene_count"] == 20].reset_index(drop=True)
    main = pd.read_csv(ml / "classification_lapX.csv")
    row = main[main["selected_gene_count"] == 20].iloc[0]
    text = er.classification_report_text(row, pc, 20, "lapX")
    w = (pc["f1"] * pc["support"]).sum() / pc["support"].sum()
    assert "%.4f" % w in text


def test_unknown_k_gives_helpful_message(ml, tmp_path):
    with pytest.raises(SystemExit) as e:
        er.main(["--laptop-id", "lapX", "--k", "7", "--classification-dir", str(ml), "--out-dir", str(tmp_path)])
    assert "Available K values" in str(e.value)


def test_missing_files_tell_you_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_model.py"):
        er.main(["--laptop-id", "nobody", "--classification-dir", str(tmp_path), "--out-dir", str(tmp_path)])
