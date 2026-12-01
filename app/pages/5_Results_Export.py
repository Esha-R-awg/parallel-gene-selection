"""Page 6 - results export."""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

st.set_page_config(page_title="Results Export", page_icon="💾", layout="wide")
C.page_header("Results export", "Download the actual measured results.")

raw = C.load_benchmarks()
summ = C.load_summary(raw)
cls, per_class, cm = C.load_classification()
hw = C.load_hardware()
info = C.dataset_info()
files = C.list_score_files()

if raw.empty and cls.empty and not files:
    C.empty_state("Nothing to export yet - no experiment has been run.",
                  "python src/python/benchmark_runner.py --laptop-id <name>")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Benchmarks")
    if raw.empty:
        st.info("No benchmark results yet.")
    else:
        st.download_button("Download benchmark CSV (all repetitions)", raw.to_csv(index=False).encode(),
                           "benchmark_results.csv", "text/csv")
        if not summ.empty:
            st.download_button("Download benchmark summary CSV (min/median/speedup/efficiency)",
                               summ.drop(columns=["series"]).to_csv(index=False).encode(),
                               "benchmark_summary.csv", "text/csv")
with c2:
    st.subheader("Classification")
    if cls.empty:
        st.info("No classification results yet.")
    else:
        st.download_button("Download classification metrics CSV", cls.to_csv(index=False).encode(),
                           "classification_metrics.csv", "text/csv")
        if not per_class.empty:
            st.download_button("Download per-class metrics CSV", per_class.to_csv(index=False).encode(),
                               "per_class_metrics.csv", "text/csv")
        if not cm.empty:
            st.download_button("Download confusion matrices CSV", cm.to_csv(index=False).encode(),
                               "confusion_matrices.csv", "text/csv")

st.subheader("Selected genes")
if not files:
    st.info("No gene-score files found.")
else:
    names = [f.name for f in files]
    name = st.selectbox("Score file", names, index=names.index("seq_scores.csv") if "seq_scores.csv" in names else 0)
    scores = C.read_scores(files[names.index(name)])
    k = st.number_input("Top-K genes to export", min_value=1, max_value=len(scores), value=min(100, len(scores)))
    out = scores.head(int(k)).copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    st.download_button("Download top-%d selected genes CSV" % k, out.to_csv(index=False).encode(),
                       "selected_genes_top%d.csv" % k, "text/csv")
    st.download_button("Download ALL gene scores CSV", scores.to_csv(index=False).encode(), "gene_scores_all.csv", "text/csv")

st.subheader("Experiment summary")
text = C.build_summary(raw, summ, cls, hw, info)
st.markdown(text)
st.download_button("Download summary (Markdown)", text.encode(), "experiment_summary.md", "text/markdown")
