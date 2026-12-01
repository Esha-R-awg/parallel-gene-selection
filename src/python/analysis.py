"""
analysis.py - turn raw benchmark rows into summary statistics, speedup and efficiency.

Definitions (fixed in advance):
  runtime       : selection_runtime_seconds  (scoring + [MPI gather] + ranking; excludes file loading)
  T_min         : MINIMUM runtime over the repetitions (course guidance: report minimum and spread)
  spread        : standard deviation, and max - min
  T1            : the SEQUENTIAL minimum runtime measured on the SAME laptop and the SAME workload
  speedup       : S(p) = T1 / Tp
  efficiency    : E(p) = S(p) / p * 100   (percent)
  p             : thread_count for OpenMP, process_count for MPI, 1 for sequential
Speedup is never computed across laptops. Rows whose correctness check failed are ignored.
"""
import numpy as np
import pandas as pd

GROUP_KEYS = ["laptop_id", "workload", "implementation", "distribution", "workers"]


def add_workers(df):
    df = df.copy()
    df["workers"] = np.where(df["implementation"] == "openmp", df["thread_count"],
                             np.where(df["implementation"] == "mpi", df["process_count"], 1)).astype(int)
    df["distribution"] = df["distribution"].fillna("n/a").replace("", "n/a")
    return df


def summarize(df):
    """df: raw benchmark rows (one per repetition). Returns one row per configuration."""
    if df.empty:
        return pd.DataFrame()
    df = add_workers(df)
    df = df[df["correctness_passed"].astype(str).str.lower() == "true"]
    if df.empty:
        return pd.DataFrame()

    g = df.groupby(GROUP_KEYS, dropna=False)
    s = g.agg(
        repetitions=("selection_runtime_seconds", "size"),
        min_s=("selection_runtime_seconds", "min"),
        median_s=("selection_runtime_seconds", "median"),
        mean_s=("selection_runtime_seconds", "mean"),
        std_s=("selection_runtime_seconds", "std"),
        max_s=("selection_runtime_seconds", "max"),
        e2e_min_s=("end_to_end_runtime_seconds", "min"),
        e2e_median_s=("end_to_end_runtime_seconds", "median"),
        peak_memory_mb_median=("peak_memory_mb", "median"),
        cpu_utilization_percent_median=("cpu_utilization_percent", "median"),
    ).reset_index()
    s["std_s"] = s["std_s"].fillna(0.0)
    s["spread_s"] = s["max_s"] - s["min_s"]

    base = s[s["implementation"] == "sequential"].set_index(["laptop_id", "workload"])
    t1 = base["min_s"].to_dict()
    t1_e2e = base["e2e_min_s"].to_dict()
    s["t1_min_s"] = [t1.get((l, w), np.nan) for l, w in zip(s["laptop_id"], s["workload"])]
    s["speedup"] = s["t1_min_s"] / s["min_s"]
    s["efficiency_percent"] = 100.0 * s["speedup"] / s["workers"]
    s["e2e_speedup"] = [t1_e2e.get((l, w), np.nan) / e if e else np.nan
                        for l, w, e in zip(s["laptop_id"], s["workload"], s["e2e_min_s"])]
    return s.sort_values(["laptop_id", "workload", "implementation", "distribution", "workers"]
                         ).reset_index(drop=True)


def karp_flatt(speedup, p):
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p), p > 1."""
    if p <= 1 or not speedup or np.isnan(speedup):
        return np.nan
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)
