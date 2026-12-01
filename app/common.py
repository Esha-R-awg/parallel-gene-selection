"""
Shared helpers for the dashboard. The dashboard ONLY displays files produced by the real
programs (benchmark_runner.py, train_model.py, the C programs). It never contains
hard-coded results.

Where it looks (override with environment variables if needed):
    results : <project>/results        (GENE_RESULTS_DIR)
    data    : <project>/data/processed (GENE_DATA_DIR)
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))
from analysis import add_workers, noise_warnings, summarize  # noqa: E402,F401

PLANNED_LAPTOPS = 3


def results_dir():
    return Path(os.environ.get("GENE_RESULTS_DIR", ROOT / "results"))


def data_dir():
    return Path(os.environ.get("GENE_DATA_DIR", ROOT / "data" / "processed"))


# ------------------------------------------------------------------ loading
BENCH_COLS = ["laptop_id", "implementation", "workload", "thread_count", "process_count",
              "selection_runtime_seconds", "end_to_end_runtime_seconds", "correctness_passed"]
CLS_COLS = ["laptop_id", "selected_gene_count", "accuracy", "macro_f1", "macro_precision", "macro_recall", "n_test"]
PER_CLASS_COLS = ["laptop_id", "selected_gene_count", "class", "precision", "recall", "f1", "support"]
CM_COLS = ["laptop_id", "selected_gene_count", "true_class", "predicted_class", "count"]


def _concat(directory, prefix, required):
    """Read every <prefix>_*.csv; files that are unreadable or lack the required columns are
    skipped with a visible warning, and rows with missing key values are dropped."""
    frames = []
    for f in sorted(Path(directory).glob(prefix + "_*.csv")):
        try:
            df = pd.read_csv(f)
        except Exception:
            st.warning("Could not read %s (skipped)" % f.name)
            continue
        missing = [c for c in required if c not in df.columns]
        if missing:
            st.warning("%s is not a valid %s file (missing columns: %s) - skipped"
                       % (f.name, prefix, ", ".join(missing)))
            continue
        frames.append(df.dropna(subset=required))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


def series_name(impl, dist):
    if impl == "mpi":
        return "MPI (%s)" % dist
    return "OpenMP" if impl == "openmp" else "Sequential"


def load_benchmarks():
    df = _concat(results_dir() / "benchmarks", "benchmark", BENCH_COLS)
    if df.empty:
        return df
    df["distribution"] = df["distribution"].fillna("n/a")
    return add_workers(df)


def load_summary(raw):
    s = summarize(raw) if not raw.empty else pd.DataFrame()
    if not s.empty:
        s["series"] = [series_name(i, d) for i, d in zip(s["implementation"], s["distribution"])]
    return s


def load_hardware():
    out = {}
    for f in sorted((results_dir() / "benchmarks").glob("hardware_*.json")):
        try:
            with open(f) as fh:
                hw = json.load(fh)
            out[hw.get("laptop_id", f.stem)] = hw
        except Exception:
            pass
    return out


def load_classification():
    d = results_dir() / "classification"
    return (_concat(d, "classification", CLS_COLS), _concat(d, "per_class", PER_CLASS_COLS),
            _concat(d, "confusion", CM_COLS))


def list_score_files():
    return sorted((results_dir() / "selected_genes").glob("*_scores.csv"))


def read_scores(path):
    df = pd.read_csv(path)
    return df.sort_values(["mi_nats", "gene_index"], ascending=[False, True]).reset_index(drop=True)


def dataset_info():
    f = data_dir() / "split_config.json"
    if not f.exists():
        return None
    with open(f) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ small UI helpers
def fmt_time(sec):
    if sec is None or pd.isna(sec):
        return "n/a"
    return "%.1f ms" % (sec * 1000) if sec < 1 else "%.2f s" % sec


def empty_state(message, command):
    st.info(message)
    st.caption("Generate it with:")
    st.code(command, language="bash")


def page_header(title, caption=None):
    st.title(title)
    if caption:
        st.caption(caption)


def filter_summary(s, laptops, workload, impls=None, workers=None):
    f = s[s["laptop_id"].isin(laptops) & (s["workload"] == workload)]
    if impls:
        f = f[f["implementation"].isin(impls)]
    if workers:
        f = f[f["workers"].isin(workers)]
    return f


def best_row(s, implementation):
    sub = s[s["implementation"] == implementation]
    return None if sub.empty else sub.loc[sub["min_s"].idxmin()]


# ------------------------------------------------------------------ text summary (page 6)
def build_summary(raw, s, cls, hw, info):
    lines = ["# Experiment summary", "",
             "Parallel Gene Selection from RNA-Seq Data for Cancer Classification", "",
             "_All numbers below were read from the result files; none are typed in._", ""]
    if info:
        lines += ["## Dataset / split",
                  "- samples: %d (train %d / test %d), genes: %d, stratified split, seed %d"
                  % (info["n_samples_total"], info["n_train"], info["n_test"], info["n_genes"], info["seed"]), ""]
    if raw is not None and not raw.empty:
        lines += ["## Benchmarks",
                  "- laptops: %s" % ", ".join(sorted(raw["laptop_id"].unique())),
                  "- repetitions per configuration: %d" % raw.groupby(
                      ["laptop_id", "workload", "implementation", "distribution", "workers"]).size().min(),
                  "- every timed configuration passed the exact-match correctness check: %s"
                  % bool(raw["correctness_passed"].astype(str).str.lower().eq("true").all()), ""]
        for lap in sorted(s["laptop_id"].unique()):
            h = hw.get(lap, {})
            lines.append("### %s - %s (%s physical / %s logical)" % (
                lap, h.get("cpu_model", "CPU unknown"), h.get("physical_cores", "?"),
                h.get("logical_processors", "?")))
            sl = s[(s["laptop_id"] == lap) & (s["workload"] == "real")]
            seq = sl[sl["implementation"] == "sequential"]
            if not seq.empty:
                lines.append("- sequential: %s (minimum over %d runs)" % (fmt_time(seq["min_s"].iloc[0]),
                                                                          seq["repetitions"].iloc[0]))
            for impl, label in (("openmp", "OpenMP"), ("mpi", "MPI")):
                b = best_row(sl, impl)
                if b is not None:
                    lines.append("- best %s: %s with %d workers -> speedup %.2fx, efficiency %.0f%%"
                                 % (label, fmt_time(b["min_s"]), b["workers"], b["speedup"],
                                    b["efficiency_percent"]))
            lines.append("")
    if cls is not None and not cls.empty:
        lines += ["## Classification (Random Forest, held-out test set)"]
        for lap, g in cls.groupby("laptop_id"):
            g = g.sort_values("selected_gene_count")
            lines.append("- %s: " % lap + "; ".join(
                "K=%d acc %.4f / macro-F1 %.4f" % (r.selected_gene_count, r.accuracy, r.macro_f1)
                for r in g.itertuples()))
        n_test = int(cls["n_test"].iloc[0]) if "n_test" in cls else None
        if n_test:
            lines.append("- test set size: %d samples (one sample = %.2f%% accuracy)" % (n_test, 100.0 / n_test))
        lines.append("")
    lines += ["## Limitations",
              "- Academic classification experiment; NOT a clinically validated diagnostic system.",
              "- Mutual-information scores show statistical association, not biological causation.",
              "- Gene ids in the dataset are positional (gene_0 ...); no gene symbols are available.",
              "- Synthetic workloads (synthetic_xS) repeat the gene matrix and are NOT extra patient data.",
              "- Speedups are computed against the SAME laptop's sequential run; laptops are never divided by each other."]
    return "\n".join(lines) + "\n"
