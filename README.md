# Parallel Gene Selection from RNA-Seq Data for Cancer Classification

Mutual-information gene selection on the UCI "gene expression cancer RNA-Seq" dataset
(801 samples, 20,531 genes, 5 classes: BRCA, KIRC, COAD, LUAD, PRAD) with sequential,
OpenMP and MPI (Open MPI) implementations, followed by Random Forest classification.
Status: see docs/CHECKLIST.md. (README is extended as each phase is finished.)

## Setup (Ubuntu / WSL2 Ubuntu)
    sudo apt update && sudo apt install -y build-essential python3-pip python3-venv
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Dataset
Download from https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
(Download button), extract so that `data.csv` and `labels.csv` are inside `data/raw/`.

## Milestone 1 commands (run from the project root)
    python src/python/inspect_dataset.py --raw-dir data/raw      # verify the files
    python src/python/prepare_data.py --raw-dir data/raw --out-dir data/processed
    make                                                         # builds bin/mi_seq
    bin/mi_seq --k 100 --bins 10 --reps 5 --out results/selected_genes/seq
    python src/python/reference_mi.py --x data/processed/train_X.bin \
        --y data/processed/train_y.bin --scores results/selected_genes/seq_scores.csv --bins 10
    pytest -q                                                    # automated tests

## Fixed algorithm definition (all implementations)
Equal-width binning per gene (10 bins, min/max from the training samples), then
I(X;Y) = sum p(b,c) ln[p(b,c)/(p(b)p(c))] in nats. Ranking: score descending, gene index ascending.
Limitation: discretisation depends on the bin count and is sensitive to outliers; scores are
not the same as scikit-learn's kNN-based mutual_info_classif.

## Milestone 2: OpenMP
    make                                   # builds bin/mi_seq and bin/mi_omp
    bin/mi_omp --threads 4 --schedule static --k 100 --bins 10 --reps 5 --out results/selected_genes/omp_t4
    python src/python/reference_mi.py --x data/processed/train_X.bin --y data/processed/train_y.bin \
        --scores results/selected_genes/seq_scores.csv --compare results/selected_genes/omp_t4_scores.csv
    # expected: "max |score difference| = 0.000e+00 ... PASS = True (STRICT exact comparison)"
Options: --schedule static|dynamic|guided, --chunk N, --scale S (SYNTHETIC replicated workload,
supplementary scaling experiment only; never present it as extra patient data).
For benchmarking, pin threads:  OMP_PROC_BIND=true OMP_PLACES=cores bin/mi_omp ...

## Milestone 3: MPI with Open MPI
Install (once, in WSL/Ubuntu):  sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev
    make                                   # also builds bin/mi_mpi when mpicc is found
    mpirun -np 4 bin/mi_mpi --dist replicate --k 100 --bins 10 --reps 5 --out results/selected_genes/mpi_p4
    python src/python/reference_mi.py --x data/processed/train_X.bin --y data/processed/train_y.bin \
        --scores results/selected_genes/seq_scores.csv --compare results/selected_genes/mpi_p4_scores.csv
Open MPI counts PHYSICAL cores as slots. To use hyper-threads add --use-hwthread-cpus
(e.g. mpirun --use-hwthread-cpus -np 12 ...). Do not use --oversubscribe for benchmarks.
--dist replicate : every process reads the data files (only gene indices are divided)
--dist scatter   : process 0 reads, then MPI_Bcast (labels) + MPI_Scatterv (each process's genes)

Timing note: selection_s is measured at process 0 from the barrier to the end of ranking.
If the machine is oversubscribed (more processes than free cores) the processes leave the barrier at
slightly different moments, so selection_s can come out a little smaller than score_s (the slowest
process's own time). On dedicated cores this effect is negligible.

## Milestone 4: machine-learning model (leakage-safe)
    python src/python/train_model.py --laptop-id hp_i5
Uses the gene scores in results/selected_genes/seq_scores.csv (computed from the TRAINING split only),
trains a Random Forest (200 trees, seed 42) for K = 10, 50, 100, 500, 1000, 2000 and all genes, and
evaluates once on the held-out test set. Writes classification_*.csv, per_class_*.csv, confusion_*.csv
to results/classification/ and selected_<impl>_K<k>.csv to results/selected_genes/.

## Milestone 5: benchmarks (run once on EACH laptop, with its own --laptop-id)
    python src/python/benchmark_runner.py --laptop-id hp_i5 --quick        # short check first
    python src/python/benchmark_runner.py --laptop-id hp_i5 --power-note "plugged in, performance mode"
Plug the laptop in, use the performance power mode, close other programs, and do not use the laptop
while it runs. Every configuration is first checked against the sequential result (exactly equal
or it is not timed), then run 7 times; each repetition is one CSV row. Outputs in results/benchmarks/:
benchmark_<id>.csv, summary_<id>.csv, hardware_<id>.json.
Options: --threads 1,2,4,8  --procs 1,2,4,8  --repeats 7  --synthetic-scales 10 (or none)
         --no-bind (if mpirun complains about core binding)  --ram-gb N (WSL2 shows only the RAM given to WSL)
Synthetic workloads (synthetic_x10 = gene matrix repeated 10 times) are a SUPPLEMENTARY scaling
experiment and are never real patient data. Speedup always uses the SAME laptop's sequential minimum.

## Milestone 6: dashboard (for the demonstration)
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
Open the address it prints (normally http://localhost:8501; from WSL2 open it in the Windows browser).
The dashboard only displays files in results/ and data/processed/ - run the pipeline first.
Results from other laptops: copy their benchmark_<id>.csv and hardware_<id>.json into results/benchmarks/
(and classification_*.csv, per_class_*.csv, confusion_*.csv into results/classification/); refresh the page.
Environment variables GENE_RESULTS_DIR / GENE_DATA_DIR point the dashboard at other folders.

## Milestone 7: running on another laptop (teammates)
Send the project folder WITHOUT data/, results/, bin/ and .venv/ (the code zip is small). Each teammate:
    sudo apt update && sudo apt install -y build-essential python3-pip python3-venv openmpi-bin libopenmpi-dev
    # download the UCI dataset, put data.csv and labels.csv in data/raw/
    bash scripts/run_on_laptop.sh <laptop_id> "plugged in, performance mode"
and sends back results_to_send_<laptop_id>.zip. Unzip it INSIDE the project root so the files land in results/.
Check that the "split fingerprint" lines printed in step 3 are identical on every laptop.

## Evaluation report (for the biology / ML audience)
    python src/python/evaluation_report.py --laptop-id hp_i5 --k 100
