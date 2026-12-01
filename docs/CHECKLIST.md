# Milestone checklist

Legend: [x] done and validated | [~] written, NOT yet run on the real dataset / laptops | [ ] pending

## Phase 1 - Inspect and prepare
- [x] Project structure, .gitignore, requirements.txt, Makefile
- [x] Dataset verified on the real files (user's run): 801 x 20,531, 5 classes, no missing values,
      no duplicate rows, 267 all-zero genes (kept; MI = 0), anonymous sample ids
- [x] prepare_data.py run on real data: 640 train / 161 test, stratified, seed 42

## Phase 2 - Sequential reference
- [x] mi_core.h (shared MI code), mi_seq.c, builds with 0 warnings
- [x] 9 automated tests pass (synthetic data): export, split, missing values, MI vs scikit-learn
      mutual_info_score on identical bins, ranking, ties, constant genes, K > genes, output format
- [x] Real-data run (user's laptop #1): selection ~0.062-0.073 s, 9/9 tests pass, C vs scikit-learn
      scores agree to 8e-16
- [x] reference_mi.py: strict exact check for C-vs-C, tolerance-aware check vs independent code
      (float near-ties can be ordered differently)
- [~] Baseline runtime on the other two laptops

## Phase 3 - OpenMP
- [x] mi_omp.c (threads, schedule static/dynamic/guided, chunk, --scale), builds with 0 warnings
- [x] 24 tests pass in total; OpenMP is byte-identical to sequential for 1,2,3,4,7 threads and every
      schedule; tests were mutation-checked (injected off-by-one and wrong-gene bugs are caught)
- [x] full-size synthetic run: identical to sequential (sandbox has 1 core, so no speed measured)
- [~] OpenMP timing on the real laptops (thread sweep, schedule comparison)
## Phase 4 - MPI (Open MPI)
- [x] mi_mpi.c: block distribution of genes (handles uneven split and processes > genes), two data modes
      (--dist replicate | scatter), MPI_Gatherv of scores, ranking at process 0, --scale supported
- [x] built with Open MPI 4.1.6, 0 warnings; 43 tests pass in total (19 MPI tests: np = 1,2,3,4,7 x both modes,
      7 processes on 5 genes, K > genes, ties, scaled workload, bad arguments)
- [x] full-size synthetic run: np = 1,2,5,8 x both modes give byte-identical scores and top-K as sequential
- [x] mutation-checked: dropped-remainder bug and wrong-scatter-offset bug fail the tests; a wrong gather
      displacement makes the program hang (caught by the 120 s timeout in the tests)
- [~] MPI timing on the real laptops (not measured: the test machine had 1 core)
## Phase 5 - ML (Random Forest, leakage-safe, K sweep)   [ ]
## Phase 6 - Benchmarks on 3 laptops (+ optional multi-node MPI)   [ ]
## Phase 7 - Streamlit dashboard   [ ]
## Phase 8 - Final validation, README, slides   [ ]
