"""
benchmark_runner.py - run the sequential, OpenMP and MPI programs systematically on THIS laptop.

Run from the project root, for example:
    python src/python/benchmark_runner.py --laptop-id hp_i5 --power-note "plugged in, performance mode"
    python src/python/benchmark_runner.py --laptop-id hp_i5 --quick        # 1-2 minute smoke run

Method (follows the course guidance):
  1. CORRECTNESS FIRST: every configuration is run once and its output files are compared
     byte-for-byte with the sequential reference. A configuration that does not match is
     NOT timed and the run ends with an error.
  2. Every timed repetition is a separate process launch (--reps 1). Each launch performs one
     untimed warm-up inside the program, then one timed run. Default: 7 repetitions.
  3. Each repetition is saved as its own CSV row (nothing is averaged away).
  4. selection_runtime_seconds = scoring (+ MPI gather) + ranking, excluding file loading.
     end_to_end_runtime_seconds = wall-clock of the whole process launch (includes mpirun start-up,
     file loading and the warm-up run).
  5. peak_memory_mb: peak resident memory (for MPI: SUM over all processes = whole-job usage).
     cpu_utilization_percent = 100 * CPU seconds used by the process tree / wall seconds
     (100 = one core fully busy; 400 = four cores busy). MPI processes busy-wait, so this
     overstates useful work for MPI.
  6. SUPPLEMENTARY synthetic workloads (--synthetic-scales) repeat the gene matrix S times to
     study scaling. They are labelled "synthetic_xS" and are NOT extra patient data.

Outputs (in --out-dir):
    benchmark_<laptop_id>.csv   raw rows, one per repetition
    summary_<laptop_id>.csv     min / median / std, speedup, efficiency
    hardware_<laptop_id>.json   exact machine and software configuration
An earlier benchmark file for the same laptop id is moved to <out-dir>/archive/ first.
"""
import argparse
import csv
import datetime
import filecmp
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import summarize  # noqa: E402
from hw_info import collect     # noqa: E402

COLUMNS = [
    "experiment_id", "timestamp", "laptop_id", "cpu_model", "physical_cores", "logical_processors",
    "ram_gb", "operating_system", "compiler_version", "mpi_version", "implementation",
    "thread_count", "process_count", "sample_count", "gene_count", "selected_gene_count",
    "repetition", "selection_runtime_seconds", "end_to_end_runtime_seconds", "peak_memory_mb",
    "cpu_utilization_percent", "correctness_passed",
    # extra columns
    "workload", "distribution", "schedule", "binding", "score_seconds", "rank_seconds",
    "gather_seconds", "scatter_seconds", "load_seconds",
]


# ----------------------------------------------------------------------------- helpers
def parse_kv(tokens):
    d = {}
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            d[k] = v
    return d


def parse_output(text):
    """Return (info dict, list of RESULT dicts) from a program's stdout."""
    info, results = {}, []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "INFO":
            info.update(parse_kv(parts[1:]))
        elif parts[0] == "RESULT" and len(parts) > 2:
            r = parse_kv(parts[2:])
            r["impl"] = parts[1]
            results.append(r)
    return info, results


def same_files(a, b):
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)


def default_workers(logical):
    xs, p = [1], 2
    while p < logical:
        xs.append(p)
        p *= 2
    xs.append(logical)
    return sorted(set(xs))


def parse_int_list(s):
    return [int(x) for x in s.split(",") if x.strip()]


# ----------------------------------------------------------------------------- commands
def mpi_flags(p, hw, no_bind, extra):
    flags = []
    if os.geteuid() == 0:
        flags.append("--allow-run-as-root")
    phys = hw["physical_cores"]
    if p > phys:
        flags.append("--use-hwthread-cpus")
    binding = "none"
    if not no_bind:
        unit = "core" if p <= phys else "hwthread"
        flags += ["--map-by", unit, "--bind-to", unit]
        binding = "mpi map-by/bind-to %s" % unit
    flags += extra.split()
    return flags, binding


def build_command(cfg, a, hw, scale, out_prefix, reps=1):
    data = ["--x", os.path.join(a.data_dir, "train_X.bin"), "--y", os.path.join(a.data_dir, "train_y.bin"),
            "--genes", os.path.join(a.data_dir, "genes.txt"), "--k", str(a.k), "--bins", str(a.bins),
            "--reps", str(reps), "--scale", str(scale), "--out", out_prefix]
    env = dict(os.environ)
    impl = cfg["implementation"]
    if impl == "sequential":
        return [os.path.join(a.bin_dir, "mi_seq")] + data, env, "none"
    if impl == "openmp":
        t = cfg["threads"]
        places = "cores" if t <= hw["physical_cores"] else "threads"
        env["OMP_PROC_BIND"] = "true"
        env["OMP_PLACES"] = places
        return ([os.path.join(a.bin_dir, "mi_omp")] + data + ["--threads", str(t), "--schedule", "static"],
                env, "OMP_PLACES=%s" % places)
    p = cfg["procs"]
    flags, binding = mpi_flags(p, hw, a.no_bind, a.mpi_extra)
    return (["mpirun"] + flags + ["-np", str(p), os.path.join(a.bin_dir, "mi_mpi")] + data +
            ["--dist", cfg["dist"]], env, binding)


def run_process(cmd, env, timeout):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return proc, wall, cpu


# ----------------------------------------------------------------------------- main logic
def config_label(cfg):
    if cfg["implementation"] == "sequential":
        return "sequential"
    if cfg["implementation"] == "openmp":
        return "openmp threads=%d" % cfg["threads"]
    return "mpi procs=%d dist=%s" % (cfg["procs"], cfg["dist"])


def build_configs(a, scale, mpi_ok):
    cfgs = [{"implementation": "sequential"}]
    cfgs += [{"implementation": "openmp", "threads": t} for t in a.threads]
    if mpi_ok:
        dists = a.dists if scale == 1 else ["scatter"]   # replicate would copy the scaled data into every process
        for d in dists:
            cfgs += [{"implementation": "mpi", "procs": p, "dist": d} for p in a.procs]
    return cfgs


def check_correctness(cfg, a, hw, scale, scratch, ref_prefix):
    prefix = os.path.join(scratch, "chk")
    cmd, env, _ = build_command(cfg, a, hw, scale, prefix)
    proc, _, _ = run_process(cmd, env, a.timeout)
    if proc.returncode != 0:
        return False, "program failed (exit %d): %s" % (proc.returncode, (proc.stderr or proc.stdout)[-400:])
    ok = same_files(prefix + "_topk.csv", ref_prefix + "_topk.csv")
    if scale == 1:
        ok = ok and same_files(prefix + "_scores.csv", ref_prefix + "_scores.csv")
    return ok, "" if ok else "output differs from the sequential reference"


def make_row(base, cfg, info, res, wall, cpu, rep, workload, binding, a):
    impl = cfg["implementation"]
    mem = info.get("peak_rss_mb_sum") if impl == "mpi" else info.get("peak_rss_mb")
    row = dict(base)
    row.update({
        "implementation": impl,
        "thread_count": int(res.get("threads", 1)),
        "process_count": int(res.get("procs", 1)),
        "sample_count": int(info.get("samples", 0)),
        "gene_count": int(info.get("genes", 0)),
        "selected_gene_count": a.k,
        "repetition": rep,
        "selection_runtime_seconds": float(res["selection_s"]),
        "end_to_end_runtime_seconds": round(wall, 6),
        "peak_memory_mb": float(mem) if mem else "",
        "cpu_utilization_percent": round(100.0 * cpu / wall, 1) if wall > 0 else "",
        "correctness_passed": True,
        "workload": workload,
        "distribution": cfg.get("dist", "n/a"),
        "schedule": "static" if impl == "openmp" else "n/a",
        "binding": binding,
        "score_seconds": res.get("score_s", ""),
        "rank_seconds": res.get("rank_s", ""),
        "gather_seconds": res.get("gather_s", ""),
        "scatter_seconds": info.get("scatter_s", "") if impl == "mpi" else "",
        "load_seconds": info.get("load_s", ""),
    })
    return row


def run_benchmarks(a):
    hw = collect(a.laptop_id, a.power_note, a.ram_gb)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "hardware_%s.json" % hw["laptop_id"]), "w") as f:
        json.dump(hw, f, indent=2)

    for b in ("mi_seq", "mi_omp"):
        if not os.path.exists(os.path.join(a.bin_dir, b)):
            sys.exit("ERROR: %s/%s not found. Run `make` first." % (a.bin_dir, b))
    mpi_ok = shutil.which("mpirun") is not None and os.path.exists(os.path.join(a.bin_dir, "mi_mpi"))
    if not mpi_ok:
        print("WARNING: MPI not available (mpirun or bin/mi_mpi missing) - skipping MPI benchmarks.")

    logical = hw["logical_processors"]
    for name in ("threads", "procs"):
        over = [x for x in getattr(a, name) if x > logical]
        if over and not a.allow_oversubscribe:
            print("WARNING: dropping %s %s (> %d logical processors on this machine)" % (name, over, logical))
            setattr(a, name, [x for x in getattr(a, name) if x <= logical])

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = "%s_%s" % (hw["laptop_id"], stamp)
    out_csv = os.path.join(a.out_dir, "benchmark_%s.csv" % hw["laptop_id"])
    if os.path.exists(out_csv):
        os.makedirs(os.path.join(a.out_dir, "archive"), exist_ok=True)
        old = os.path.join(a.out_dir, "archive", "benchmark_%s_%s.csv" % (
            hw["laptop_id"], datetime.datetime.fromtimestamp(os.path.getmtime(out_csv)).strftime("%Y%m%d_%H%M%S")))
        shutil.move(out_csv, old)
        print("Previous results archived to", old)

    base = {"experiment_id": exp_id, "laptop_id": hw["laptop_id"], "cpu_model": hw["cpu_model"],
            "physical_cores": hw["physical_cores"], "logical_processors": hw["logical_processors"],
            "ram_gb": hw["ram_gb"], "operating_system": hw["operating_system"],
            "compiler_version": hw["compiler_version"], "mpi_version": hw["mpi_version"]}

    workloads = [1] + [s for s in a.synthetic_scales if s > 1]
    plan = [(s, c) for s in workloads for c in build_configs(a, s, mpi_ok)]
    failures = []
    scratch = tempfile.mkdtemp(prefix="genebench_")
    print("Laptop: %s | %s | %d physical / %d logical | repeats: %d | configurations: %d"
          % (hw["laptop_id"], hw["cpu_model"], hw["physical_cores"], logical, a.repeats, len(plan)))

    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        ref_prefixes = {}
        for i, (scale, cfg) in enumerate(plan, 1):
            workload = "real" if scale == 1 else "synthetic_x%d" % scale
            tag = "[%d/%d] %-9s %-26s" % (i, len(plan), workload, config_label(cfg))

            if scale not in ref_prefixes:           # sequential reference for this workload
                ref = os.path.join(scratch, "ref_x%d" % scale)
                cmd, env, _ = build_command({"implementation": "sequential"}, a, hw, scale, ref)
                proc, _, _ = run_process(cmd, env, a.timeout)
                if proc.returncode != 0:
                    sys.exit("ERROR: sequential reference failed:\n" + (proc.stderr or proc.stdout))
                ref_prefixes[scale] = ref

            ok, why = check_correctness(cfg, a, hw, scale, scratch, ref_prefixes[scale])
            if not ok:
                print(tag, "CORRECTNESS FAILED -> not timed:", why)
                failures.append((workload, config_label(cfg), why))
                continue

            times = []
            for rep in range(1, a.repeats + 1):
                prefix = os.path.join(scratch, "run")
                cmd, env, binding = build_command(cfg, a, hw, scale, prefix)
                proc, wall, cpu = run_process(cmd, env, a.timeout)
                if proc.returncode != 0:
                    print(tag, "RUN FAILED:", (proc.stderr or proc.stdout)[-300:])
                    failures.append((workload, config_label(cfg), "run failed"))
                    break
                info, results = parse_output(proc.stdout)
                if len(results) != 1:
                    print(tag, "unexpected output (no single RESULT line)")
                    failures.append((workload, config_label(cfg), "unparseable output"))
                    break
                row = make_row(base, cfg, info, results[0], wall, cpu, rep, workload, binding, a)
                row["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
                writer.writerow(row)
                times.append(row["selection_runtime_seconds"])
            fh.flush()
            if times:
                print(tag, "min %.4f s | median %.4f s | %d reps | correctness OK"
                      % (min(times), sorted(times)[len(times) // 2], len(times)))

    shutil.rmtree(scratch, ignore_errors=True)
    return hw, out_csv, failures


def write_summary(hw, out_csv, out_dir):
    import pandas as pd
    df = pd.read_csv(out_csv)
    s = summarize(df)
    path = os.path.join(out_dir, "summary_%s.csv" % hw["laptop_id"])
    s.to_csv(path, index=False)
    if not s.empty:
        cols = ["workload", "implementation", "distribution", "workers", "min_s", "std_s", "speedup",
                "efficiency_percent"]
        print("\nSUMMARY (selection runtime, minimum over repetitions; speedup vs this laptop's own sequential run)")
        print(s[cols].to_string(index=False, float_format=lambda x: "%.4f" % x))
    print("\nWrote:", out_csv, "\n       ", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laptop-id", required=True, help="short name, e.g. hp_i5, hp_i7, hp_victus_i9")
    ap.add_argument("--power-note", default="", help="e.g. 'plugged in, performance mode'")
    ap.add_argument("--ram-gb", type=float, help="override RAM (WSL2 reports only the memory assigned to WSL)")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/benchmarks")
    ap.add_argument("--bin-dir", default="bin")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--threads", type=parse_int_list, help="OpenMP thread counts, e.g. 1,2,4,8")
    ap.add_argument("--procs", type=parse_int_list, help="MPI process counts, e.g. 1,2,4,8")
    ap.add_argument("--dists", default="replicate,scatter")
    ap.add_argument("--synthetic-scales", default="10", help="comma list, or 'none'")
    ap.add_argument("--no-bind", action="store_true", help="do not pin threads/processes to cores")
    ap.add_argument("--mpi-extra", default="", help="extra mpirun flags, e.g. '--oversubscribe'")
    ap.add_argument("--allow-oversubscribe", action="store_true",
                    help="keep worker counts above the logical CPU count (for testing only; invalid for benchmarks)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--quick", action="store_true", help="small, fast run for checking the setup")
    a = ap.parse_args(argv)

    logical = os.cpu_count() or 1
    if a.quick:
        a.repeats = min(a.repeats, 5)
        a.threads = a.threads or [w for w in (1, 2) if w <= logical]
        a.procs = a.procs or [w for w in (1, 2) if w <= logical]
        a.dists, a.synthetic_scales = "replicate", "none"
    a.threads = a.threads or default_workers(logical)
    a.procs = a.procs or default_workers(logical)
    a.dists = [d for d in a.dists.split(",") if d]
    a.synthetic_scales = [] if a.synthetic_scales == "none" else parse_int_list(a.synthetic_scales)
    if a.repeats < 5:
        print("NOTE: the course guidance asks for at least 5 repetitions (you chose %d)." % a.repeats)

    hw, out_csv, failures = run_benchmarks(a)
    write_summary(hw, out_csv, a.out_dir)
    if failures:
        print("\nFAILURES (%d):" % len(failures))
        for f in failures:
            print("  ", f)
        return 1
    print("\nAll configurations passed the correctness check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
