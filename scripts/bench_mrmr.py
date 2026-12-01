#!/usr/bin/env python3
"""
bench_mrmr.py - strong-scaling benchmark of the mRMR programs on ONE laptop.

Run from the project root, after `make` and prepare_data.py:
    python scripts/bench_mrmr.py --laptop-id hp_i5
    python scripts/bench_mrmr.py --laptop-id hp_i5 --quick      # short check, NOT for final results

What it does (same discipline as benchmark_runner.py):
  1. CORRECTNESS FIRST: every configuration's output file must be byte-identical to the sequential
     program's, otherwise the run stops (a faster wrong answer is worthless).
  2. TIMING: one untimed warm-up plus --reps timed repetitions inside each program run; the
     minimum is the headline number, the spread is reported too.
  3. Configurations: sequential; OpenMP with t threads; MPI with p processes; HYBRID with p processes
     x t threads (p*t = total workers). Workers go up to the number of logical cores.
  4. speedup S = T_sequential / T_parallel (same laptop), efficiency E = S / workers.

Outputs (results/benchmarks/):
    mrmr_benchmark_<id>.csv   every repetition of every configuration
    mrmr_summary_<id>.csv     per configuration: min, median, spread, speedup, efficiency, comm share
"""
import argparse
import itertools
import json
import os
import platform
import re
import subprocess
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse(stdout):
    rows = []
    for line in stdout.splitlines():
        if line.startswith("RESULT,"):
            parts = line.strip().split(",")
            d = {"impl": parts[1]}
            for kv in parts[2:]:
                k, v = kv.split("=")
                d[k] = float(v) if re.match(r"^-?[0-9.eE+-]+$", v) else v
            rows.append(d)
    return rows


def mpi_prefix(procs, oversubscribe):
    cmd = ["mpirun"]
    if oversubscribe:
        cmd.append("--oversubscribe")
    if os.geteuid() == 0:
        cmd.append("--allow-run-as-root")
    return cmd + ["--bind-to", "none", "-np", str(procs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laptop-id", required=True)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/benchmarks")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-workers", type=int, default=0, help="0 = number of logical cores")
    ap.add_argument("--scale", type=int, default=1, help="SYNTHETIC workload multiplier (label results as synthetic)")
    ap.add_argument("--oversubscribe", action="store_true", help="allow more workers than cores (not for final results)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    cores = os.cpu_count() or 1
    maxw = a.max_workers or cores
    if a.quick:
        a.reps, a.k, maxw = 2, 10, min(maxw, 2)
    os.makedirs(a.out_dir, exist_ok=True)
    have_mpi = os.path.exists("bin/mrmr_mpi") and subprocess.run(["which", "mpirun"], capture_output=True).returncode == 0
    d = a.data_dir
    base = ["--x", f"{d}/train_X.bin", "--y", f"{d}/train_y.bin", "--genes", f"{d}/genes.txt",
            "--k", str(a.k), "--reps", str(a.reps), "--scale", str(a.scale)]

    workers = [w for w in (1, 2, 4, 6, 8, 12, 16, 24, 32) if w <= maxw]
    if maxw not in workers:
        workers.append(maxw)
    configs = [("sequential", 1, 1)]
    configs += [("openmp", 1, t) for t in workers]
    if have_mpi:
        configs += [("mpi", p, 1) for p in workers]
        configs += [("hybrid", p, t) for p in workers for t in workers
                    if p >= 2 and t >= 2 and p * t <= maxw]
    else:
        print("mpirun / bin/mrmr_mpi not found: MPI and hybrid configurations skipped")

    out_ref = os.path.join(a.out_dir, f"_mrmr_ref_{a.laptop_id}")
    all_rows = []
    ref_bytes = None
    for impl, p, t in configs:
        prefix = f"{out_ref}_{impl}_{p}_{t}"
        if impl == "sequential":
            cmd = ["bin/mrmr_seq"] + base + ["--out", prefix]
        elif impl == "openmp":
            cmd = ["bin/mrmr_omp", "--threads", str(t)] + base + ["--out", prefix]
        else:
            cmd = mpi_prefix(p, a.oversubscribe) + ["bin/mrmr_mpi", "--threads", str(t)] + base + ["--out", prefix]
        env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
        if r.returncode != 0:
            sys.exit(f"FAILED: {' '.join(cmd)}\n{r.stderr}\n{r.stdout}")
        out_bytes = open(prefix + "_topk.csv", "rb").read()
        os.remove(prefix + "_topk.csv")
        if ref_bytes is None:
            ref_bytes = out_bytes
        elif out_bytes != ref_bytes:
            sys.exit(f"CORRECTNESS CHECK FAILED: {impl} p={p} t={t} output differs from the sequential output")
        rows = parse(r.stdout)
        for row in rows:
            row.update(config=impl, procs=p, threads=t, workers=p * t, laptop_id=a.laptop_id,
                       workload="real" if a.scale == 1 else f"synthetic_x{a.scale}")
        all_rows += rows
        best = min(x["total_s"] for x in rows)
        print(f"  {impl:10s} procs={p:<2d} threads={t:<2d}  best total {best * 1000:8.1f} ms   (output identical to sequential)")
    df = pd.DataFrame(all_rows)
    suffix = "" if a.scale == 1 else f"_x{a.scale}"
    df.to_csv(os.path.join(a.out_dir, f"mrmr_benchmark_{a.laptop_id}{suffix}.csv"), index=False)

    g = df.groupby(["config", "procs", "threads", "workers"]).agg(
        min_s=("total_s", "min"), median_s=("total_s", "median"), max_s=("total_s", "max"),
        select_min_s=("select_s", "min"), bin_min_s=("bin_s", "min"),
        comm_min_s=("comm_s", "min") if "comm_s" in df else ("total_s", "min")).reset_index()
    if "comm_s" not in df:
        g["comm_min_s"] = float("nan")
    t1 = float(g[g.config == "sequential"].min_s.iloc[0])
    g["spread_s"] = g.max_s - g.min_s
    g["speedup"] = t1 / g.min_s
    g["efficiency_percent"] = 100.0 * g.speedup / g.workers
    g["comm_share_percent"] = 100.0 * g.comm_min_s / g.min_s
    g.insert(0, "laptop_id", a.laptop_id)
    g.to_csv(os.path.join(a.out_dir, f"mrmr_summary_{a.laptop_id}{suffix}.csv"), index=False)
    with open(os.path.join(a.out_dir, f"mrmr_hardware_{a.laptop_id}.json"), "w") as f:
        json.dump({"laptop_id": a.laptop_id, "logical_cores": cores, "platform": platform.platform(),
                   "python": platform.python_version(), "k": a.k, "reps": a.reps}, f, indent=2)
    pd.set_option("display.width", 200)
    print()
    print(g[["config", "procs", "threads", "workers", "min_s", "spread_s", "speedup", "efficiency_percent",
             "comm_share_percent"]].round(3).to_string(index=False))
    for f in _glob(out_ref):
        os.remove(f)


def _glob(prefix):
    import glob
    return glob.glob(prefix + "*")


if __name__ == "__main__":
    main()
