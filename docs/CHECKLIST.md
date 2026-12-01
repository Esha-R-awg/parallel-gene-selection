# Project status

Legend: [x] done and checked | [~] partly done | [ ] not done

## Done
- [x] Dataset checked and prepared: 801 x 20,531, 5 classes, stratified 80/20 split (seed 42) made before selection
- [x] Sequential, OpenMP and MPI (Open MPI) versions of the mutual-information filter; identical outputs
- [x] Independent check against scikit-learn `mutual_info_score` on identical bins (agreement better than 1e-15)
- [x] Benchmark method: correctness first, one warm-up, 7 repetitions, minimum and spread, speedup, efficiency
- [x] Random Forest classification with accuracy, macro-F1, per-class metrics and confusion matrix
- [x] Streamlit dashboard that reads the real CSV files
- [x] Automated tests (pytest)
- [x] Cross-validation with selection inside each fold, K from 1 to all genes, ANOVA and random baselines,
      gene-set stability, label-permutation test, scikit-learn `mutual_info_classif` comparison
      (`src/python/cv_experiments.py`, outputs in `results/cv/`)
- [x] Benchmarks imported for two laptops (i5-1235U, i7-11370H) in `results/`
- [x] mRMR (redundancy-aware selection) in C: sequential, OpenMP, MPI and hybrid MPI+OpenMP;
      byte-identical outputs, matches an independent scikit-learn reference, tests in `tests/test_mrmr.py`
- [x] mRMR against plain MI by cross-validation (`src/python/mrmr_vs_mi.py`): clearly better at 2 to 10 genes, no difference from 20
- [x] mRMR scaling benchmark script written and smoke-tested (`scripts/bench_mrmr.py`)

## Still to do
- [ ] Run `python scripts/bench_mrmr.py --laptop-id <id>` on every laptop and import the mRMR summaries
- [ ] Add mRMR to the dashboard pages
- [~] Import the third laptop (i7-1355U); its sequential baseline was noisy, so a clean re-run is needed
      (`python scripts/import_results.py <zip> --new-id <id>`)
- [ ] Optional: dashboard screenshots in `docs/images/`

## Known limitations (also stated in the README)
- One dataset with anonymous sample ids, so a patient-wise split is not possible
- Gene selection itself takes about 60 ms, so parallel speedup is small in absolute terms
- All laptops ran under WSL2; no multi-node MPI run and no hybrid MPI+OpenMP version
- Scaling limits were not profiled
- No i9 laptop was measured
