# Parallel Gene Selection from RNA-Seq Data for Cancer Classification

Mutual-information (MI) gene selection on the UCI *gene expression cancer RNA-Seq* dataset, implemented three ways
(sequential C, OpenMP, MPI with Open MPI), benchmarked on several laptops, and followed by a Random Forest cancer
classifier. A Streamlit dashboard shows the real result files.

Course project (Team 3), B.Tech Artificial Intelligence and Data Science, Amrita Vishwa Vidyapeetham.

## Highlights

- **One MI function, three implementations.** `gene_mi()` in `src/c/common/mi_core.h` is shared by the sequential, OpenMP and MPI programs.
  Their outputs are byte-identical, and an independent scikit-learn check on identical bins agrees to better than 1e-15.
- **Leakage-safe.** The train/test split is made before selection, and gene scores come from training samples only.
  The cross-validation experiments redo the selection inside every fold.
- **Honest benchmarking.** Correctness is checked first, then one warm-up and 7 timed repetitions. The minimum and spread are reported.
  Speedup is measured against the sequential run on the same laptop. A noise warning appears when a baseline varies by more than 25%.
- **Classification.** With 10 genes the classifier reaches about 98.8% accuracy (cross-validated); with 100 genes about 99.8%.
- **Redundancy-aware selection (mRMR).** Sequential, OpenMP, MPI and hybrid MPI+OpenMP versions give identical gene lists, and an
  independent scikit-learn check agrees. With 2 to 10 genes mRMR is clearly more accurate than ranking by MI alone.
  mRMR needs one pass over all genes per selected gene (K = 50 steps), so it is far more expensive than plain MI, and parallelism pays off more.
- **Tested.** Automated tests with `pytest` (some need the built programs and the prepared data).

## Problem and dataset

| Item | Value |
|---|---|
| Source | UCI *gene expression cancer RNA-Seq* (TCGA samples) |
| Samples x genes | 801 x 20,531 |
| Classes | BRCA 300, KIRC 146, LUAD 141, PRAD 136, COAD 78 |
| Quality | no missing values, no duplicate rows, 267 all-zero genes (kept, MI = 0) |
| Sample ids | anonymous, so a patient-wise split is not possible |
| Split | stratified 80/20, seed 42: 640 train / 161 test |

The raw data is not stored in this repository. Download it from
<https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq>.

## Pipeline

```
data.csv + labels.csv -> inspect_dataset.py -> prepare_data.py (split, binary files)
      -> mi_seq / mi_omp / mi_mpi (score every gene, rank, write top-K)
      -> train_model.py (Random Forest on the top-K genes) -> evaluation_report.py
      -> benchmark_runner.py (timings) -> Streamlit dashboard
```

## How it works

**Score.** For each gene the values are cut into 10 equal-width bins (between that gene's minimum and maximum, computed on the training samples).
The score is the mutual information, in nats, between the binned gene and the cancer class:

`MI(gene; class) = sum over bins b and classes c of p(b,c) * ln( p(b,c) / (p(b) * p(c)) )`

Genes are ranked by score (highest first, gene index breaks ties) and the top K are kept.

**Parallel design.** Every gene is scored independently, so the work splits cleanly across genes.

| | OpenMP | MPI (Open MPI) |
|---|---|---|
| Model | threads, shared memory | processes, message passing |
| Split | `parallel for` over genes, static schedule | block of genes per rank |
| Combine | threads write into a shared score array | `MPI_Gatherv` to rank 0, which ranks |
| Data | shared | `--dist replicate` (every rank reads the data) or `--dist scatter` (rank 0 distributes it) |

**Correctness.** The ranking is deterministic. Tests compare all three programs for several thread and process counts, and check
the scores against scikit-learn `mutual_info_score`.

**Benchmark method.** One warm-up, 7 repetitions, minimum time and spread reported. Speedup S = T1 / Tp against the same laptop's
sequential run, efficiency E = S / p. A synthetic 10x larger workload is reported separately and labelled synthetic.

## Results

All numbers below come from the CSV files in `results/`.

### Speed (selection step, real data)

![Speedup on two laptops](docs/images/speedup_two_laptops.png)

| Laptop (WSL2) | Sequential | Best OpenMP | Best MPI (scatter) | Fastest time |
|---|---|---|---|---|
| Intel i5-1235U (6C / 12T) | 62.6 ms | 4.29x at 12 threads | 5.07x at 12 ranks | 12 ms |
| Intel i7-11370H (4C / 8T) | 66.9 ms | 3.40x at 8 threads | 3.39x at 8 ranks | 20 ms |

Speedup rises to about 2x at 2 workers and then flattens at 3 to 5x. A serial part (the final ranking, about 3% of the work)
and small total runtime limit it; Amdahl's law with 3% serial work caps the speedup near 9x at 12 workers.
The reasons for the flattening were not profiled. Core counts are as reported by WSL2. A third laptop (i7-1355U) is pending import.

### Classification

Cross-validation: 5 folds x 3 repeats (15 test folds), gene selection redone inside every training fold, Random Forest (200 trees, seed 42, no tuning).
Mean over the 15 folds:

| Genes kept (K) | Accuracy | Macro-F1 |
|---|---|---|
| 1 | 0.689 | 0.592 |
| 5 | 0.960 | 0.940 |
| 10 | 0.988 | 0.983 |
| 20 | 0.996 | 0.996 |
| 100 | 0.998 | 0.999 |
| 1,000 | 0.997 | 0.997 |
| all 20,531 | 0.996 | 0.997 |

![Macro-F1 against the number of genes kept](docs/images/cv_f1_vs_k.png)

Comparison at the same folds (macro-F1):

| Selector | K = 10 | K = 100 |
|---|---|---|
| Mutual information | 0.983 | 0.999 |
| ANOVA F-score | 0.908 | 0.995 |
| Randomly chosen genes | 0.783 | 0.980 |

Other checks (`results/cv/`):

- **Label-permutation test.** Shuffling the labels drops accuracy to 0.32 (K = 10) and 0.35 (K = 100), about chance (the largest class is 37.5%). The results are not an artefact of the pipeline.
- **Stability.** The top-K gene set barely changes between folds: mean Jaccard overlap 0.83 at K = 10 and 0.82 at K = 100.
- **scikit-learn `mutual_info_classif`.** It gives the same accuracy (0.988 at K = 10, 0.999 at K = 100) and 90% / 86% overlap in the selected genes. Its selection took about 43 s per fold on the machine used, against about 0.5 s for the NumPy version of the binned MI used here. These are different estimators, so this is not a like-for-like timing comparison.

### mRMR: does removing redundancy help?

Plain MI ranks every gene on its own, so the top genes can be near-copies of each other. mRMR (minimum redundancy, maximum relevance)
picks genes one at a time: each new gene must carry class information that the genes already chosen do not.
Same 15 cross-validation folds, selection inside each training fold, macro-F1 on the held-out fold:

![mRMR against plain mutual-information ranking](docs/images/mrmr_vs_mi.png)

| Genes kept (K) | MI only | mRMR | Folds where mRMR is better / worse |
|---|---|---|---|
| 2 | 0.834 | 0.887 | 14 / 1 |
| 3 | 0.890 | 0.942 | 14 / 1 |
| 5 | 0.940 | 0.977 | 12 / 3 |
| 10 | 0.983 | 0.990 | 8 / 2 |
| 20 | 0.996 | 0.997 | 3 / 2 |
| 50 | 0.998 | 0.998 | 1 / 1 |

For 2 to 5 genes the difference is large and consistent. At 10 genes it is small, and from 20 genes upward there is no real difference.
The genes in the mRMR set also share less information with each other (mean pairwise MI at K = 10: 0.42 against 0.51).
The p-values in `results/cv/mrmr_vs_mi_paired.csv` are optimistic, because the folds share training samples, and they are not corrected for testing seven values of K.

**How mRMR is parallelised.** The K steps are inherently sequential (step t+1 needs the winner of step t), but within a step the genes are independent.

| | OpenMP | MPI | Hybrid |
|---|---|---|---|
| Split | threads own fixed blocks of genes | each process owns a block of genes and bins only its block | processes own blocks, threads split each block |
| Per step | one parallel region, thread-local winners merged | `MPI_Allreduce(MAXLOC)` for the winner, `MPI_Bcast` of its N-byte bin vector | both |
| Run | `bin/mrmr_omp --threads 4` | `mpirun -np 4 bin/mrmr_mpi` | `mpirun -np 2 bin/mrmr_mpi --threads 4` |

Ties always go to the lower gene index and every gene's redundancy is accumulated in the same order, so all versions return byte-identical files.
The MPI programs report `comm_s`, the time spent in the per-step communication. Scaling measurements for mRMR are produced with `python scripts/bench_mrmr.py --laptop-id <id>`.

### Single fixed split

The original 640/161 split gives accuracy 0.9876 for every K from 10 to all genes (macro-F1 0.9799 at K = 10, 0.9893 otherwise).
Both errors are LUAD samples predicted as BRCA. The Wilson 95% interval for 159/161 correct is about 95.6% to 99.7%.

![Confusion matrix, K = 100](docs/images/confusion_K100_hp_i5.png)

### Reading the results honestly

- This dataset is easy. Even 100 random genes give macro-F1 0.98, so MI selection shows its value mainly at small K (10 genes: 0.98 against 0.78 for random genes and 0.91 for ANOVA).
- The selection step takes about 60 ms. Parallelism helps, but the saving is a few tens of milliseconds. The project demonstrates correct parallel design and honest measurement more than a practical need for speed.
- The laptops differ, and they run Linux under WSL2, so timings are noisy and indicative only.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Pages: HPC performance, gene selection, cancer classification, experiment comparison, results export. It reads the files in `results/` and shows a noise warning when a sequential baseline varies a lot.

## Quick start (Ubuntu or WSL2 Ubuntu)

```bash
git clone https://github.com/Esha-R-awg/parallel-gene-selection.git
cd parallel-gene-selection
sudo apt update && sudo apt install -y build-essential python3-pip python3-venv openmpi-bin libopenmpi-dev
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset into `data/raw/` (`data.csv` and `labels.csv`), then:

```bash
python src/python/inspect_dataset.py --raw-dir data/raw
python src/python/prepare_data.py
make                      # builds bin/mi_seq, bin/mi_omp, bin/mi_mpi
pytest -q                 # run the tests
```

## Running the pipeline

```bash
# selection: one program at a time (see the header of each .c file for all options)
bin/mi_seq --k 100 --reps 5 --out results/selected_genes/seq
bin/mi_omp --threads 8 --k 100 --out results/selected_genes/omp
mpirun -np 4 bin/mi_mpi --k 100 --dist scatter --out results/selected_genes/mpi

# classification and report
python src/python/train_model.py --laptop-id my_laptop
python src/python/evaluation_report.py --laptop-id my_laptop --k 100

# timings and robustness experiments
python src/python/benchmark_runner.py --laptop-id my_laptop
python src/python/cv_experiments.py            # cross-validation, baselines, permutation test (a few minutes)
python src/python/mrmr_vs_mi.py                # mRMR against plain MI (about 5 minutes)

# mRMR: one program at a time, then the scaling benchmark and the independent check
bin/mrmr_seq --k 50 --out results/selected_genes/mrmr_seq
bin/mrmr_omp --threads 4 --k 50 --out results/selected_genes/mrmr_omp
mpirun -np 2 bin/mrmr_mpi --threads 2 --k 50 --out results/selected_genes/mrmr_mpi
python scripts/bench_mrmr.py --laptop-id my_laptop
python src/python/reference_mrmr.py --selected results/selected_genes/mrmr_seq_topk.csv --k 50
```

## Benchmarking other laptops

On each teammate's laptop, after the setup above:

```bash
bash scripts/run_on_laptop.sh <laptop_id> "plugged in, performance mode"
```

It creates `results_to_send_<laptop_id>.zip`. On your own machine import it with:

```bash
python scripts/import_results.py results_to_send_<laptop_id>.zip --new-id <laptop_id>
```

## Repository structure

```
src/c/            common/mi_core.h, sequential/, openmp/, mpi/
src/python/       prepare_data, train_model, evaluation_report, benchmark_runner,
                  cv_experiments, reference_mi, analysis, hw_info
app/              Streamlit dashboard (streamlit_app.py + pages/)
scripts/          run_on_laptop.sh, import_results.py
tests/            pytest suite
results/          benchmarks/, classification/, plots/, cv/, selected_genes/seq_scores.csv
docs/             CHECKLIST.md, dataset_report.txt, images/
```

## Limitations

- One dataset, with anonymous sample ids, so a patient-wise split is not possible.
- The fixed split has only 161 test samples. The cross-validation experiments reduce that problem but use pooled samples from the same dataset.
- Selection takes about 60 ms, so absolute savings are small.
- Laptops only (WSL2): no multi-node MPI run. Causes of the scaling limit were not profiled.
- mRMR is the greedy "MID" form only, and its parallel scaling has been tested for correctness but not yet measured on the laptops.
- One laptop (i7-1355U) had a noisy sequential baseline and needs a clean re-run. No i9 laptop was measured.
- The Random Forest was not tuned, and K below 10 gives lower accuracy (see the table).
- This is an academic experiment, not a clinically validated diagnostic tool.

## Roadmap

- Scaling measurements of mRMR (OpenMP, MPI and hybrid) on all laptops, and a real multi-node MPI run.
- Full pairwise-MI (G x G) redundancy matrix, where parallelism matters even more.
- Larger or additional gene-expression datasets, and profiling of why scaling flattens.

## Team

Team 3, Amrita Vishwa Vidyapeetham. Benchmarks were run on laptops belonging to team members.

## Acknowledgements

UCI Machine Learning Repository for the dataset (derived from The Cancer Genome Atlas). Open MPI, OpenMP, scikit-learn and Streamlit.
