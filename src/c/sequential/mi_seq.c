/*
 * mi_seq.c - SEQUENTIAL reference implementation of mutual-information gene selection.
 *
 * This is the baseline T1 and the correctness reference for OpenMP and MPI.
 *
 * Usage:
 *   bin/mi_seq --x data/processed/train_X.bin --y data/processed/train_y.bin \
 *              --genes data/processed/genes.txt --k 100 --bins 10 --reps 5 \
 *              --out results/selected_genes/seq [--scale 1]
 *
 * Timing boundaries (identical in the OpenMP / MPI versions):
 *   load_s      : reading the input files (NOT included in selection time)
 *   score_s     : scoring all genes                 } timed, repeated
 *   rank_s      : sorting scores, picking top-K     } timed, repeated
 *   selection_s : score_s + rank_s  (the "gene-selection runtime" we report)
 *   One untimed warm-up run is done before the timed repetitions.
 *
 * --scale S > 1 repeats the gene matrix S times (SYNTHETIC supplementary workload).
 *
 * Machine-readable output lines start with "RESULT," (parsed by benchmark_runner.py).
 */
#include "../common/mi_core.h"

int main(int argc, char **argv) {
    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/seq");
    int k     = atoi(arg_str(argc, argv, "--k", "100"));
    int bins  = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps  = atoi(arg_str(argc, argv, "--reps", "5"));
    int scale = atoi(arg_str(argc, argv, "--scale", "1"));
    if (k < 1 || reps < 1 || scale < 1) { fprintf(stderr, "k, reps and scale must be >= 1\n"); return 1; }

    Dataset ds;
    double t0 = now_sec();
    if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) return 1;
    double load_s = now_sec() - t0;
    if (replicate_genes(&ds, scale) != 0) return 1;

    printf("INFO,impl=sequential,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d\n",
           ds.n_genes, ds.n_samples, ds.n_classes, ds.n_bins, k, ds.scale);

    double *scores = (double *)malloc((size_t)ds.n_genes * sizeof(double));
    Scored *ranked = NULL;

    /* untimed warm-up */
    score_range(&ds, 0, ds.n_genes, scores);
    ranked = rank_genes(scores, ds.n_genes);

    for (int r = 1; r <= reps; r++) {
        free(ranked);                 /* free previous result OUTSIDE the timed region */
        ranked = NULL;
        double a = now_sec();
        score_range(&ds, 0, ds.n_genes, scores);
        double b = now_sec();
        ranked = rank_genes(scores, ds.n_genes);
        double c = now_sec();
        printf("RESULT,sequential,threads=1,procs=1,rep=%d,score_s=%.6f,rank_s=%.6f,selection_s=%.6f\n",
               r, b - a, c - b, c - a);
    }

    char path[1024];
    int ok1 = 0;
    if (ds.scale == 1) {              /* full score file only for the real dataset */
        snprintf(path, sizeof(path), "%s_scores.csv", out);
        ok1 = write_scores_csv(path, &ds, scores);
    }
    snprintf(path, sizeof(path), "%s_topk.csv", out);
    int written = write_topk_csv(path, &ds, ranked, k);
    if (ok1 != 0 || written < 0) return 1;

    printf("INFO,load_s=%.6f,peak_rss_mb=%.1f,topk_rows_written=%d\n", load_s, peak_rss_mb(), written);
    free(ranked);
    free(scores);
    free_dataset(&ds);
    return 0;
}
