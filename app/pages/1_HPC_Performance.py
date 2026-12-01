"""Page 2 - HPC performance dashboard."""
import os
import sys

import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

st.set_page_config(page_title="HPC Performance", page_icon="⚡", layout="wide")
C.page_header("HPC performance", "Gene-selection runtime = scoring (+ MPI gather) + ranking; file loading excluded.")

raw = C.load_benchmarks()
if raw.empty:
    C.empty_state("No benchmark results have been generated yet.",
                  "python src/python/benchmark_runner.py --laptop-id <name>")
    st.stop()
summ = C.load_summary(raw)
hw = C.load_hardware()

laptops = sorted(raw["laptop_id"].unique())
sel_l = st.sidebar.multiselect("Laptop", laptops, default=laptops)
workloads = sorted(raw["workload"].unique(), key=lambda w: (w != "real", w))
workload = st.sidebar.selectbox("Workload", workloads,
                                help="'real' = the actual dataset. 'synthetic_xS' = gene matrix repeated S times "
                                     "(supplementary scaling test, NOT extra patient data).")
sel_i = st.sidebar.multiselect("Implementation", ["sequential", "openmp", "mpi"],
                               default=["sequential", "openmp", "mpi"])
all_workers = sorted(summ["workers"].unique().tolist())
sel_w = st.sidebar.multiselect("Threads / processes", all_workers, default=all_workers)

f = C.filter_summary(summ, sel_l, workload, sel_i, sel_w)
if f.empty or not sel_l:
    st.warning("No results match the selected filters.")
    st.stop()
for w in C.noise_warnings(summ[summ["laptop_id"].isin(sel_l) & (summ["workload"] == workload)]):
    st.warning("Measurement quality - " + w)
if workload != "real":
    st.info("Synthetic workload: the gene matrix is repeated to make the computation larger. "
            "These are supplementary scaling results, not additional patients.")

for lap in sel_l:
    sl = C.filter_summary(summ, [lap], workload)
    st.subheader(lap)
    seq = sl[sl["implementation"] == "sequential"]
    cols = st.columns(4)
    if not seq.empty:
        cols[0].metric("Sequential runtime", C.fmt_time(seq["min_s"].iloc[0]),
                       "min of %d runs" % seq["repetitions"].iloc[0], delta_color="off")
    for col, impl, label in ((cols[1], "openmp", "Best OpenMP"), (cols[2], "mpi", "Best MPI")):
        b = C.best_row(sl, impl)
        if b is not None:
            col.metric("%s (%d workers)" % (label, b["workers"]), C.fmt_time(b["min_s"]),
                       "%.2fx | eff. %.0f%%" % (b["speedup"], b["efficiency_percent"]))
    mem = sl[sl["implementation"] != "sequential"]["peak_memory_mb_median"]
    if not mem.empty:
        cols[3].metric("Peak memory (range)", "%.0f-%.0f MB" % (sl["peak_memory_mb_median"].min(),
                                                              sl["peak_memory_mb_median"].max()))
    h = hw.get(lap)
    if h:
        with st.expander("Hardware and software of %s" % lap):
            st.table({"Item": list(h.keys()), "Value": [str(v) for v in h.values()]})

st.subheader("Repeated-run timing spread")
rr = raw[raw["laptop_id"].isin(sel_l) & (raw["workload"] == workload) &
         raw["implementation"].isin(sel_i) & raw["workers"].isin(sel_w)].copy()
rr["configuration"] = [C.series_name(i, d) + " x%d" % w for i, d, w in
                       zip(rr["implementation"], rr["distribution"], rr["workers"])]
fig = px.box(rr, x="configuration", y="selection_runtime_seconds", color="laptop_id", points="all",
             title="Every repetition (box = spread) - %s workload" % workload,
             labels={"selection_runtime_seconds": "selection runtime (s)"}, template="plotly_dark")
st.plotly_chart(fig)

st.subheader("Benchmark table")
cols = ["laptop_id", "series", "workers", "repetitions", "min_s", "median_s", "std_s", "spread_s", "speedup",
        "efficiency_percent", "e2e_median_s", "peak_memory_mb_median", "cpu_utilization_percent_median"]
st.dataframe(f[cols].round(5))
st.caption("min/median/std over repetitions. speedup = this laptop's sequential minimum / configuration minimum. "
           "e2e = whole process launch incl. start-up and loading. peak memory for MPI = sum over all processes. "
           "CPU utilisation: 100 = one core busy (MPI processes busy-wait, so it overstates useful work).")

st.subheader("Laptops side by side")
if len(sel_l) < 2:
    st.info("Only one laptop selected/found so far. Run the benchmark on the other laptops and copy their "
            "benchmark_*.csv and hardware_*.json files into results/benchmarks/.")
else:
    fig = px.bar(f, x="series", y="min_s", color="laptop_id", barmode="group", facet_col="workers",
                 title="Minimum runtime per laptop (each laptop has its own sequential baseline)",
                 labels={"min_s": "selection runtime (s)", "series": ""}, template="plotly_dark")
    st.plotly_chart(fig)
