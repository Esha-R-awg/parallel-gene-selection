"""Page 3 - gene selection."""
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

st.set_page_config(page_title="Gene Selection", page_icon="🧬", layout="wide")
C.page_header("Gene selection", "Genes ranked by mutual information with the cancer class (training samples only).")

files = C.list_score_files()
if not files:
    C.empty_state("No gene-score files found in results/selected_genes/.",
                  "bin/mi_seq --k 100 --bins 10 --reps 5 --out results/selected_genes/seq")
    st.stop()

names = [f.name for f in files]
default = names.index("seq_scores.csv") if "seq_scores.csv" in names else 0
chosen = st.sidebar.selectbox("Score file (implementation / run)", names, index=default)
scores = C.read_scores(files[names.index(chosen)])
n_genes = len(scores)

k = st.sidebar.slider("Top-K genes", 1, min(n_genes, 2000), min(100, n_genes))
top = scores.head(k)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Original genes", "{:,}".format(n_genes))
c2.metric("Selected (K)", "{:,}".format(k))
c3.metric("Retained", "%.2f%%" % (100.0 * k / n_genes))
c4.metric("Genes with zero MI", "{:,}".format(int((scores["mi_nats"] == 0).sum())),
          help="Constant (e.g. all-zero) genes carry no information about the class.")

fig = px.bar(top.head(25).iloc[::-1], x="mi_nats", y="gene_id", orientation="h", template="plotly_dark",
             title="Top %d of the selected genes (mutual information, nats)" % min(25, k),
             labels={"mi_nats": "mutual information (nats)", "gene_id": ""})
st.plotly_chart(fig)

fig = px.line(scores.head(min(n_genes, 2000)).reset_index().rename(columns={"index": "rank"}),
              x="rank", y="mi_nats", template="plotly_dark", title="Score by rank (first 2000 genes)",
              labels={"mi_nats": "mutual information (nats)"})
fig.add_vline(x=k, line_dash="dash", annotation_text="K = %d" % k)
st.plotly_chart(fig)

st.subheader("Selected genes")
view = top.copy()
view.insert(0, "rank", np.arange(1, k + 1))
st.dataframe(view)
st.caption("Gene ids are positional (gene_0 ...): the UCI file has no gene symbols. Mutual information measures "
           "statistical association with the cancer label, not biological causation or clinical importance.")

st.subheader("Do all implementations select the same genes?")
if len(files) < 2:
    st.info("Only one score file found. Run the OpenMP / MPI programs to compare, e.g. "
            "`bin/mi_omp --threads 4 --out results/selected_genes/omp_t4` and "
            "`mpirun -np 4 bin/mi_mpi --out results/selected_genes/mpi_p4`.")
else:
    ref_name = "seq_scores.csv" if "seq_scores.csv" in names else names[0]
    ref = C.read_scores(files[names.index(ref_name)])
    raw_ref = pd.read_csv(files[names.index(ref_name)])["mi_nats"].to_numpy()
    rows = []
    for f in files:
        other = C.read_scores(f)
        raw_other = pd.read_csv(f)["mi_nats"].to_numpy()
        same_len = len(raw_other) == len(raw_ref)
        rows.append({"file": f.name, "compared with": ref_name,
                     "scores identical (bit-for-bit)": bool(same_len and np.array_equal(raw_other, raw_ref)),
                     "max |score difference|": float(np.max(np.abs(raw_other - raw_ref))) if same_len else float("nan"),
                     "same top-%d genes" % k: bool(set(other["gene_index"].head(k)) == set(ref["gene_index"].head(k))),
                     "identical ranking order": bool(np.array_equal(other["gene_index"], ref["gene_index"]))})
    st.dataframe(pd.DataFrame(rows))
