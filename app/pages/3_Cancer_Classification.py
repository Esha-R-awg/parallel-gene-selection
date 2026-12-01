"""Page 4 - cancer classification."""
import os
import sys

import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

st.set_page_config(page_title="Cancer Classification", page_icon="🔬", layout="wide")
C.page_header("Cancer classification", "Random Forest on the top-K genes, evaluated once on the held-out test set.")

cls, per_class, cm = C.load_classification()
if cls.empty:
    C.empty_state("No classification results found.", "python src/python/train_model.py --laptop-id <name>")
    st.stop()

laptops = sorted(cls["laptop_id"].unique())
lap = st.sidebar.selectbox("Results from laptop", laptops)
c = cls[cls["laptop_id"] == lap].sort_values("selected_gene_count")
ks = c["selected_gene_count"].tolist()
k = st.sidebar.selectbox("Number of selected genes (K)", ks, index=min(2, len(ks) - 1))
row = c[c["selected_gene_count"] == k].iloc[0]
n_test = int(row["n_test"])

st.markdown("**Classifier:** %s (%d trees, random seed %d) | **Selected genes:** %d%s | **Test samples:** %d"
            % (row["model_name"], row["n_estimators"], row["random_seed"], k,
               " (all genes - no selection)" if row["is_baseline_all_genes"] else "", n_test))

m = st.columns(5)
m[0].metric("Accuracy", "%.4f" % row["accuracy"])
m[1].metric("Macro-F1", "%.4f" % row["macro_f1"])
m[2].metric("Macro precision", "%.4f" % row["macro_precision"])
m[3].metric("Macro recall", "%.4f" % row["macro_recall"])
m[4].metric("Training time", C.fmt_time(row["training_runtime_seconds"]))
st.caption("The test set has %d samples, so ONE sample = %.2f%% accuracy. Differences smaller than that between "
           "K values are not meaningful." % (n_test, 100.0 / n_test))

left, right = st.columns(2)
cmk = cm[(cm["laptop_id"] == lap) & (cm["selected_gene_count"] == k)]
if not cmk.empty:
    order = list(dict.fromkeys(cmk["true_class"]))
    mat = cmk.pivot(index="true_class", columns="predicted_class", values="count").loc[order, order]
    fig = px.imshow(mat, text_auto=True, color_continuous_scale="Blues", template="plotly_dark",
                    labels=dict(x="predicted class", y="true class", color="samples"),
                    title="Confusion matrix (K = %d)" % k)
    left.plotly_chart(fig)
pk = per_class[(per_class["laptop_id"] == lap) & (per_class["selected_gene_count"] == k)]
if not pk.empty:
    right.markdown("**Per-class metrics (K = %d)**" % k)
    right.dataframe(pk[["class", "precision", "recall", "f1", "support"]].round(4))

st.subheader("Effect of the number of selected genes")
long = c.melt(id_vars=["selected_gene_count"], value_vars=["accuracy", "macro_f1"], var_name="metric")
fig = px.line(long, x="selected_gene_count", y="value", color="metric", markers=True, log_x=True,
              template="plotly_dark", title="Classification performance vs number of selected genes (log scale)",
              labels={"selected_gene_count": "selected genes (K)", "value": "score"})
st.plotly_chart(fig)
st.dataframe(c[["selected_gene_count", "accuracy", "macro_f1", "macro_precision", "macro_recall",
                "training_runtime_seconds", "prediction_runtime_seconds"]].round(5))
st.caption("Academic experiment on one fixed stratified split - not a clinically validated diagnostic system.")
