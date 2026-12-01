"""Page 5 - experiment comparison charts."""
import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

st.set_page_config(page_title="Experiment Comparison", page_icon="📊", layout="wide")
C.page_header("Experiment comparison", "Every chart is drawn from the measured result files.")

raw = C.load_benchmarks()
cls, per_class, cm = C.load_classification()
if raw.empty and cls.empty:
    C.empty_state("No results found yet.", "python src/python/benchmark_runner.py --laptop-id <name>")
    st.stop()

summ = C.load_summary(raw)
tabs = st.tabs(["Runtime", "Speedup", "Efficiency", "Across laptops", "OpenMP vs MPI",
                "Classification vs K", "Confusion matrix", "Tables"])

if not summ.empty:
    laptops = sorted(summ["laptop_id"].unique())
    sel_l = st.sidebar.multiselect("Laptop", laptops, default=laptops)
    workloads = sorted(summ["workload"].unique(), key=lambda w: (w != "real", w))
    workload = st.sidebar.selectbox("Workload", workloads)
    log_axes = st.sidebar.checkbox("Log axes (runtime)", value=False)
    f = C.filter_summary(summ, sel_l, workload)
    par = f[f["implementation"] != "sequential"]
    _quality = C.noise_warnings(summ[summ["laptop_id"].isin(sel_l) & (summ["workload"] == workload)])
    if _quality:
        st.warning("Some measurements in this selection are noisy, so speedups are uncertain. Details are on the "
                   "'HPC performance' page.\n\n" + "\n\n".join(_quality[:3]))
    label = "workload: %s" % workload


def need_data(tab, df):
    if summ.empty:
        tab.info("No benchmark results yet.")
        return False
    if df.empty:
        tab.warning("No results match the selected filters.")
        return False
    return True


with tabs[0]:
    if need_data(tabs[0], f):
        fig = px.line(f, x="workers", y="min_s", color="series", facet_col="laptop_id", markers=True,
                      log_x=log_axes, log_y=log_axes, template="plotly_dark",
                      title="Execution time vs worker count (minimum of repetitions; %s)" % label,
                      labels={"workers": "threads / processes", "min_s": "selection runtime (s)"})
        st.plotly_chart(fig)
        st.caption("Sequential appears as a single point at 1 worker. Lower is better.")

with tabs[1]:
    if need_data(tabs[1], par):
        fig = px.line(par, x="workers", y="speedup", color="series", facet_col="laptop_id", markers=True,
                      template="plotly_dark", title="Speedup vs worker count (%s)" % label,
                      labels={"workers": "threads / processes", "speedup": "speedup = T1 / Tp"})
        xs = sorted(par["workers"].unique())
        for i in range(par["laptop_id"].nunique()):            # one ideal line in every laptop panel
            fig.add_trace(go.Scatter(x=[min(xs), max(xs)], y=[min(xs), max(xs)], mode="lines",
                                     line=dict(dash="dot", color="gray"), name="ideal (linear)",
                                     showlegend=(i == 0)), row=1, col=i + 1)
        st.plotly_chart(fig)
        st.caption("T1 = sequential minimum on the SAME laptop. The dotted line is perfect scaling. "
                   "Below 1 means slower than sequential.")

with tabs[2]:
    if need_data(tabs[2], par):
        fig = px.line(par, x="workers", y="efficiency_percent", color="series", facet_col="laptop_id",
                      markers=True, template="plotly_dark", title="Parallel efficiency vs worker count (%s)" % label,
                      labels={"workers": "threads / processes", "efficiency_percent": "efficiency E = S / p (%)"})
        st.plotly_chart(fig)
        st.caption("100% = perfect scaling. Efficiency falls when work is serial (ranking), when workers share "
                   "physical cores (hyper-threads), or when overheads dominate.")

with tabs[3]:
    if need_data(tabs[3], f):
        ws = sorted(f["workers"].unique())
        w = st.selectbox("Worker count to compare", ws, index=len(ws) - 1)
        g = f[f["workers"] == w]
        if len(sel_l) < 2:
            st.info("Only one laptop found/selected so far - run the benchmark on the others to compare.")
        fig = px.bar(g, x="laptop_id", y="min_s", color="series", barmode="group", template="plotly_dark",
                     title="Runtime on each laptop with %d worker(s) (%s)" % (w, label),
                     labels={"min_s": "selection runtime (s)", "laptop_id": "laptop"})
        st.plotly_chart(fig)
        st.caption("Different hardware, so absolute times differ. Speedups are always relative to each laptop's own "
                   "sequential run - laptops are never divided by each other.")

with tabs[4]:
    if need_data(tabs[4], par):
        fig = px.bar(par, x="workers", y="speedup", color="series", barmode="group", facet_col="laptop_id",
                     template="plotly_dark", title="OpenMP vs MPI speedup (%s)" % label,
                     labels={"workers": "threads / processes", "speedup": "speedup"})
        st.plotly_chart(fig)
        st.caption("The measurements decide which is faster; neither is faster by definition.")

with tabs[5]:
    if cls.empty:
        st.info("No classification results yet.")
    else:
        n_test = int(cls["n_test"].iloc[0])
        for metric, title in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
            fig = px.line(cls.sort_values("selected_gene_count"), x="selected_gene_count", y=metric,
                          color="laptop_id", markers=True, log_x=True, template="plotly_dark",
                          title="%s vs number of selected genes" % title,
                          labels={"selected_gene_count": "selected genes (K, log scale)", metric: title})
            st.plotly_chart(fig)
        st.caption("Test set = %d samples; one sample = %.2f%% accuracy." % (n_test, 100.0 / n_test))

with tabs[6]:
    if cm.empty:
        st.info("No classification results yet.")
    else:
        lap = st.selectbox("Laptop", sorted(cm["laptop_id"].unique()), key="cm_lap")
        ks = sorted(cm[cm["laptop_id"] == lap]["selected_gene_count"].unique())
        k = st.selectbox("K (final classifier)", ks, index=min(2, len(ks) - 1), key="cm_k")
        g = cm[(cm["laptop_id"] == lap) & (cm["selected_gene_count"] == k)]
        order = list(dict.fromkeys(g["true_class"]))
        mat = g.pivot(index="true_class", columns="predicted_class", values="count").loc[order, order]
        st.plotly_chart(px.imshow(mat, text_auto=True, color_continuous_scale="Blues", template="plotly_dark",
                                  labels=dict(x="predicted class", y="true class", color="samples"),
                                  title="Confusion matrix, K = %d (held-out test set)" % k))

with tabs[7]:
    if not summ.empty:
        st.markdown("**Benchmark summary**")
        st.dataframe(f.drop(columns=["series"]).round(5))
    if not cls.empty:
        st.markdown("**Classification results**")
        st.dataframe(cls.drop(columns=["split_configuration"], errors="ignore").round(5))
