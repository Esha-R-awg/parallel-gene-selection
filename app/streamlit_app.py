"""
Project Overview (page 1).  Start the dashboard from the project root with:
    streamlit run app/streamlit_app.py
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

st.set_page_config(page_title="Parallel Gene Selection", page_icon="🧬", layout="wide")
C.page_header("Parallel Gene Selection from RNA-Seq Data for Cancer Classification",
              "High-Performance and Cloud Computing project - sequential vs OpenMP vs MPI (Open MPI)")

st.markdown("""
**Problem.** RNA-sequencing describes every tumour sample with thousands of gene-expression values.
Using all of them is expensive, and most genes carry little information about the cancer type.
We rank genes by **mutual information** with the cancer class, keep the top *K*, and ask two questions:

1. How much faster can gene selection be made with **OpenMP** (threads) and **MPI** (processes)?
2. How does the number of selected genes affect **classification performance** (Random Forest)?
""")

raw = C.load_benchmarks()
summ = C.load_summary(raw)
hw = C.load_hardware()
cls, per_class, cm = C.load_classification()
info = C.dataset_info()
score_files = C.list_score_files()

st.subheader("Dataset")
if info:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Samples (total)", info["n_samples_total"])
    c2.metric("Gene features", "{:,}".format(info["n_genes"]))
    c3.metric("Cancer classes", len(info["class_to_int"]))
    c4.metric("Training samples", info["n_train"])
    c5.metric("Test samples", info["n_test"])
    st.caption("UCI *Gene Expression Cancer RNA-Seq* (TCGA Pan-Cancer, HiSeq). Stratified train/test split "
               "made BEFORE gene selection (seed %d). Classes: %s." % (info["seed"], ", ".join(info["class_to_int"])))
    st.bar_chart({"train": info["train_class_counts"], "test": info["test_class_counts"]})
else:
    C.empty_state("Dataset not prepared yet (no split_config.json found).",
                  "python src/python/prepare_data.py --raw-dir data/raw --out-dir data/processed")

st.subheader("The three implementations")
a, b, c = st.columns(3)
a.markdown("**Sequential (C)**  \nOne core scores the genes one after another. The reference result "
           "and the baseline time *T1*.")
b.markdown("**OpenMP (C)**  \nThreads on one computer share the data; the loop over genes is split among threads. "
           "Shared memory, no copying.")
c.markdown("**MPI / Open MPI (C)**  \nSeparate processes each score a block of genes and send the scores to process 0, "
           "which ranks them. Message passing - the same code can span several computers.")
st.caption("All three call the same scoring function, so their scores are identical (checked bit-for-bit).")

st.subheader("Experiment status")
rows = []
rows.append(("Dataset prepared and split", "done" if info else "pending"))
rows.append(("Gene-score files from the C programs", "%d file(s): %s" % (len(score_files), ", ".join(
    f.name for f in score_files)) if score_files else "pending"))
if raw.empty:
    rows.append(("Benchmarks", "pending"))
else:
    laps = sorted(raw["laptop_id"].unique())
    ok = bool(raw["correctness_passed"].astype(str).str.lower().eq("true").all())
    rows.append(("Benchmarks", "%d of %d planned laptops: %s | all passed correctness check: %s"
                 % (len(laps), C.PLANNED_LAPTOPS, ", ".join(laps), ok)))
rows.append(("Classification results", "%d laptop(s), K values: %s" % (
    cls["laptop_id"].nunique(), sorted(cls["selected_gene_count"].unique().tolist())) if not cls.empty else "pending"))
st.table({"Component": [r[0] for r in rows], "Status": [r[1] for r in rows]})

if not summ.empty:
    st.subheader("Headline results (real dataset)")
    for lap in sorted(summ["laptop_id"].unique()):
        sl = summ[(summ["laptop_id"] == lap) & (summ["workload"] == "real")]
        seq = sl[sl["implementation"] == "sequential"]
        if seq.empty:
            continue
        h = hw.get(lap, {})
        st.markdown("**%s** - %s" % (lap, h.get("cpu_model", "")))
        m = st.columns(3)
        m[0].metric("Sequential (min)", C.fmt_time(seq["min_s"].iloc[0]))
        for col, impl, label in ((m[1], "openmp", "Best OpenMP"), (m[2], "mpi", "Best MPI")):
            br = C.best_row(sl, impl)
            if br is not None:
                col.metric("%s (%d workers)" % (label, br["workers"]), C.fmt_time(br["min_s"]),
                           "%.2fx speedup" % br["speedup"])

st.warning("Academic classification experiment - not a clinically validated diagnostic system. "
           "Mutual-information scores indicate statistical association, not biological causation.")
