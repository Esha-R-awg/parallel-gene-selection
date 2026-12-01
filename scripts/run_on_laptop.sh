#!/usr/bin/env bash
# =============================================================================
# run_on_laptop.sh - run the whole project on ONE laptop and pack the results.
#
# Usage (from inside the project folder, in WSL / Ubuntu):
#     bash scripts/run_on_laptop.sh <laptop_id> ["power note"]
# Example:
#     bash scripts/run_on_laptop.sh hp_i7 "plugged in, performance mode"
#
# Before the first run you need:
#   1. the tools:  sudo apt update && sudo apt install -y build-essential python3-pip python3-venv openmpi-bin libopenmpi-dev
#   2. the dataset: download "gene expression cancer RNA-Seq" from
#      https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
#      and extract it so that data.csv and labels.csv are inside  data/raw/
#
# Optional: QUICK=1 bash scripts/run_on_laptop.sh hp_i7     (short test run, NOT for final results)
#
# At the end it creates  results_to_send_<laptop_id>.zip  - send that ONE file back.
# Plug the laptop in, choose the performance power mode, close other programs and do not
# use the laptop while the benchmark step runs.
# =============================================================================
set -euo pipefail

ID="${1:-}"
NOTE="${2:-plugged in, performance mode}"
if [ -z "$ID" ]; then
  echo "Usage: bash scripts/run_on_laptop.sh <laptop_id> [\"power note\"]"
  echo "Example: bash scripts/run_on_laptop.sh hp_i7"
  exit 1
fi
case "$ID" in *[!A-Za-z0-9_-]*) echo "laptop_id may only contain letters, digits, _ and -"; exit 1;; esac

cd "$(dirname "$0")/.."
step() { echo; echo "================ $* ================"; }
fail() { echo; echo "STOPPED: $*"; exit 1; }
INSTALL="sudo apt update && sudo apt install -y build-essential python3-pip python3-venv openmpi-bin libopenmpi-dev"

step "1/8  checking the tools"
for t in gcc make python3 mpicc mpirun; do
  command -v "$t" >/dev/null 2>&1 || fail "'$t' is not installed. Install everything with:
  $INSTALL"
done
echo "gcc:    $(gcc --version | head -1)"
echo "mpirun: $(mpirun --version | head -1)"

step "2/8  python environment"
if [ -z "${VIRTUAL_ENV:-}" ]; then
  [ -d .venv ] || python3 -m venv .venv || fail "could not create a virtual environment. Run: $INSTALL"
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
pip install -q -r requirements.txt || fail "pip could not install the requirements (is the internet on?)"
echo "python: $(python --version)"

step "3/8  checking the dataset"
if ! find data/raw -name data.csv 2>/dev/null | grep -q . || ! find data/raw -name labels.csv 2>/dev/null | grep -q .; then
  fail "data.csv and labels.csv were not found inside data/raw/
Download the dataset from https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
and extract it so the two files are inside data/raw/ (any sub-folder is fine). Then run this script again."
fi
python src/python/inspect_dataset.py --raw-dir data/raw | tail -12
python src/python/prepare_data.py --raw-dir data/raw --out-dir data/processed > /dev/null
echo
echo "Split fingerprint (must be IDENTICAL on every laptop):"
sha256sum data/processed/train_sample_ids.csv data/processed/test_sample_ids.csv | cut -c1-16,65-

step "4/8  building the C programs"
make clean > /dev/null
make 2>&1 | grep -E "warning|error|cc " || true
[ -x bin/mi_seq ] && [ -x bin/mi_omp ] && [ -x bin/mi_mpi ] || fail "the programs were not built (see messages above)"

step "5/8  running the automated tests (must all pass)"
python -m pytest -q || fail "some tests failed - please send the output above to Esha. No benchmark was run."

step "6/8  gene selection + cancer classification"
mkdir -p results/selected_genes
bin/mi_seq --k 100 --bins 10 --reps 5 --out results/selected_genes/seq | tail -2
python src/python/train_model.py --laptop-id "$ID" | tail -12
python src/python/evaluation_report.py --laptop-id "$ID" --k 100 > /dev/null

step "7/8  benchmark (this takes several minutes - do not use the laptop meanwhile)"
EXTRA=""
[ "${QUICK:-0}" = "1" ] && EXTRA="--quick"
python src/python/benchmark_runner.py --laptop-id "$ID" --power-note "$NOTE" $EXTRA

step "8/8  packing the results"
python - "$ID" <<'PY'
import os, sys, zipfile
i = sys.argv[1]
files = ["results/benchmarks/benchmark_%s.csv" % i, "results/benchmarks/summary_%s.csv" % i,
         "results/benchmarks/hardware_%s.json" % i, "results/classification/classification_%s.csv" % i,
         "results/classification/per_class_%s.csv" % i, "results/classification/confusion_%s.csv" % i]
missing = [f for f in files if not os.path.exists(f)]
if missing:
    sys.exit("missing result files: %s" % missing)
out = "results_to_send_%s.zip" % i
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f)
print("Created %s (%d KB)" % (out, os.path.getsize(out) // 1024))
PY
echo
echo "DONE. Send the file  results_to_send_${ID}.zip  to Esha."
