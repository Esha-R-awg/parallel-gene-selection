# What is in the results/ folder?

The files are **CSV** (plain-text tables, can be opened in Excel but are not Excel files). Every program
writes its raw numbers to CSV; the dashboard and the pictures are drawn from them. Nothing is typed in by hand.

## Where are the evaluation metrics (accuracy, precision, recall, F1, confusion matrix)?
Run:  `python src/python/evaluation_report.py --laptop-id <your_id> --k 100`
It prints a classification report and saves the confusion-matrix picture in `plots/`.
The dashboard page **Cancer classification** shows the same metrics interactively.

| Folder | File | What it contains |
|---|---|---|
| `classification/` | `classification_<id>.csv` | **Main metrics**: one row per K - accuracy, macro precision / recall / F1, training and prediction time |
| `classification/` | `per_class_<id>.csv` | Precision / recall / F1 / support for each cancer type, for every K |
| `classification/` | `confusion_<id>.csv` | The confusion matrix as a list (true class, predicted class, count) - the dashboard turns it into a picture |
| `plots/` | `evaluation_report_K<k>_<id>.txt` | Classification report in readable text form |
| `plots/` | `confusion_K<k>_<id>.png`, `per_class_K<k>_<id>.png`, `metrics_vs_K_<id>.png` | Pictures for slides / report |
| `benchmarks/` | `benchmark_<id>.csv` | Raw timing: ONE ROW PER REPETITION of every run (runtime, memory, CPU use, correctness check) |
| `benchmarks/` | `summary_<id>.csv` | Minimum / median / spread, speedup and efficiency per configuration |
| `benchmarks/` | `hardware_<id>.json` | Exact CPU, cores, RAM, OS, compiler and MPI version of that laptop |
| `benchmarks/archive/` | `benchmark_<id>_<date>.csv` | Older runs, moved here automatically - safe to ignore |
| `selected_genes/` | `*_scores.csv` | Mutual-information score of ALL genes, from the sequential / OpenMP / MPI programs (they must be identical) |
| `selected_genes/` | `*_topk.csv` | The top-K genes printed by a C program |
| `selected_genes/` | `selected_sequential_K<k>.csv` | The genes used for each K in the classification experiment |

`<id>` is the laptop name you chose with `--laptop-id`, e.g. `hp_i5`.
