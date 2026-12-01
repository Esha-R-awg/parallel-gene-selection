"""
import_results.py - install a teammate's results_to_send_<id>.zip into this project's results/ folder.

Run from the project root:
    python scripts/import_results.py ../results_to_send_hp_i7.zip
    python scripts/import_results.py ../results_to_send_hp_wsl.zip --new-id probook_i7_1355u --ram-gb 16

What it does
  * unpacks the zip safely and finds the results inside, even if the zip has an extra wrapper folder;
  * checks that the files are complete, every timed run passed the correctness check, and the
    column layout is the expected one;
  * optional fixes: --new-id (rename the laptop everywhere), --mpi-version, --ram-gb
    (WSL2 reports only the RAM given to WSL, not the laptop's real RAM);
  * recomputes the benchmark summary from the raw rows;
  * warns about noisy measurements (e.g. an unstable sequential baseline) and missing metadata;
  * copies the files into results/benchmarks/ and results/classification/.
Nothing is overwritten unless you add --overwrite.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src", "python"))
from analysis import noise_warnings, summarize        # noqa: E402
from benchmark_runner import COLUMNS as BENCH_COLUMNS  # noqa: E402

CLASSIFICATION_FILES = ("classification", "per_class", "confusion")
ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class ImportError_(Exception):
    pass


def safe_extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = os.path.normpath(os.path.join(dest, name))
            if os.path.isabs(name) or not target.startswith(os.path.normpath(dest)):
                raise ImportError_("unsafe path inside the zip: %s" % name)
        z.extractall(dest)


def find_results_root(extracted):
    """The folder that contains benchmarks/ (usually <extracted>/results or deeper)."""
    hits = [os.path.dirname(root) for root, dirs, _ in os.walk(extracted) if os.path.basename(root) == "benchmarks"]
    if not hits:
        raise ImportError_("no 'benchmarks' folder found in the zip - is this a results_to_send_<id>.zip?")
    if len(hits) > 1:
        raise ImportError_("more than one 'benchmarks' folder found in the zip: %s" % hits)
    return hits[0]


def read_strings(path):
    """Read a CSV as text, exactly as written (so 'n/a' and empty cells survive unchanged)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def import_zip(zip_path, results_dir="results", new_id=None, mpi_version=None, ram_gb=None,
               overwrite=False, dry_run=False, out=print):
    if new_id is not None and not ID_RE.match(new_id):
        raise ImportError_("--new-id may only contain letters, digits, _ and -")
    tmp = tempfile.mkdtemp(prefix="import_results_")
    try:
        safe_extract(zip_path, tmp)
        root = find_results_root(tmp)
        bdir = os.path.join(root, "benchmarks")
        jsons = [f for f in os.listdir(bdir) if f.startswith("hardware_") and f.endswith(".json")]
        if len(jsons) != 1:
            raise ImportError_("expected exactly one hardware_<id>.json, found %d" % len(jsons))
        old_id = jsons[0][len("hardware_"):-len(".json")]
        new = new_id or old_id

        bench_path = os.path.join(bdir, "benchmark_%s.csv" % old_id)
        if not os.path.exists(bench_path):
            raise ImportError_("benchmark_%s.csv is missing from the zip" % old_id)
        raw = read_strings(bench_path)
        missing = [c for c in BENCH_COLUMNS if c not in raw.columns]
        if missing:
            raise ImportError_("benchmark file lacks columns: %s" % missing)
        if not raw["correctness_passed"].str.lower().eq("true").all():
            raise ImportError_("some rows did NOT pass the correctness check - these results cannot be used")

        with open(os.path.join(bdir, jsons[0])) as fh:
            hw = json.load(fh)

        # ----------------------------------------------------------- optional fixes
        if new != old_id:
            hw["laptop_id"] = new
        if mpi_version:
            hw["mpi_version"] = mpi_version
            raw["mpi_version"] = mpi_version
        if ram_gb is not None:
            hw["ram_gb"] = ram_gb
            raw["ram_gb"] = str(ram_gb)
        if new != old_id:
            raw["laptop_id"] = new
            raw["experiment_id"] = raw["experiment_id"].str.replace(old_id, new, regex=False)

        # ----------------------------------------------------------- classification files
        cls_frames, notes = {}, []
        cdir = os.path.join(root, "classification")
        for name in CLASSIFICATION_FILES:
            p = os.path.join(cdir, "%s_%s.csv" % (name, old_id))
            if os.path.exists(p):
                df = read_strings(p)
                if new != old_id:
                    df["laptop_id"] = new
                    df["experiment_id"] = df["experiment_id"].str.replace(old_id, new, regex=False)
                cls_frames[name] = df
            else:
                notes.append("classification file %s_%s.csv is missing" % (name, old_id))

        # ----------------------------------------------------------- summary + report
        numeric = pd.read_csv(os.path.join(bdir, "benchmark_%s.csv" % old_id))
        numeric["laptop_id"] = new
        summ = summarize(numeric)
        warns = noise_warnings(summ)
        if str(hw.get("mpi_version", "")).lower() in ("unavailable", "", "not installed"):
            notes.append("MPI version is not recorded (mpi_version = %r). Run `mpirun --version` on that laptop and "
                         "re-import with --mpi-version \"<that text>\" --overwrite." % hw.get("mpi_version"))
        if "WSL2" in str(hw.get("operating_system", "")) and ram_gb is None:
            notes.append("RAM %.1f GB is only what WSL2 can see. If the laptop has more (e.g. 16 GB), re-import with "
                         "--ram-gb 16 --overwrite." % float(hw.get("ram_gb") or 0))

        reps = raw.groupby(["workload", "implementation", "distribution", "thread_count", "process_count"]).size()
        out("Laptop: %s  ->  imported as: %s" % (old_id, new))
        out("CPU:    %s | %s physical / %s logical | RAM %s GB | %s" % (
            hw.get("cpu_model"), hw.get("physical_cores"), hw.get("logical_processors"), hw.get("ram_gb"),
            hw.get("operating_system")))
        out("Rows:   %d | workloads: %s | repetitions per configuration: %d to %d | correctness: all passed"
            % (len(raw), sorted(raw["workload"].unique()), reps.min(), reps.max()))
        for w in warns:
            out("WARNING: " + w)
        for n in notes:
            out("NOTE: " + n)

        # ----------------------------------------------------------- install
        targets = {os.path.join(results_dir, "benchmarks", "benchmark_%s.csv" % new): raw,
                   os.path.join(results_dir, "benchmarks", "summary_%s.csv" % new): summ,
                   os.path.join(results_dir, "benchmarks", "hardware_%s.json" % new): hw}
        for name, df in cls_frames.items():
            targets[os.path.join(results_dir, "classification", "%s_%s.csv" % (name, new))] = df
        clash = [t for t in targets if os.path.exists(t)]
        if clash and not overwrite and not dry_run:
            raise ImportError_("these files already exist (use --overwrite to replace them):\n  " + "\n  ".join(clash))
        if dry_run:
            out("Dry run: nothing written. Would write %d files." % len(targets))
            return new
        for path, obj in targets.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if path.endswith(".json"):
                with open(path, "w") as fh:
                    json.dump(obj, fh, indent=2)
            else:
                obj.to_csv(path, index=False)
        out("Installed %d files into %s/ . Refresh the dashboard to see %s." % (len(targets), results_dir, new))
        return new
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="path to results_to_send_<id>.zip")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--new-id", help="rename the laptop, e.g. probook_i7_1355u")
    ap.add_argument("--mpi-version", help="text printed by `mpirun --version` on that laptop")
    ap.add_argument("--ram-gb", type=float, help="the laptop's real RAM in GB")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="check and report only; write nothing")
    a = ap.parse_args(argv)
    try:
        import_zip(a.zip, a.results_dir, a.new_id, a.mpi_version, a.ram_gb, a.overwrite, a.dry_run)
    except (ImportError_, zipfile.BadZipFile, FileNotFoundError) as e:
        print("ERROR:", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
