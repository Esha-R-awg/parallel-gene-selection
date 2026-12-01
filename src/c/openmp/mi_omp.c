/*
 * mi_omp.c - OpenMP (shared-memory) version of mutual-information gene selection.
 *
 * Same logical computation as mi_seq.c: it calls the SAME gene_mi() from mi_core.h.
 * Only the loop over genes is parallelised, so scores must be bit-for-bit identical
 * to the sequential ones.
 *
 * Usage:
 *   bin/mi_omp --threads 4 --schedule static --chunk 0 --k 100 --bins 10 --reps 5 \
 *              --out results/selected_genes/omp_t4 [--scale 1]
 *
 * Why the parallel loop is correct (no race conditions):
 *   - Gene j is scored independently of every other gene.
 *   - Thread-local data (min/max, the joint-count table, the bin counts) are local variables
 *     inside gene_mi(), so each thread has its own copy on its own stack.
 *   - The only shared WRITE is scores[j]; every j is written by exactly ONE thread.
 *   - X, y and the Dataset are shared but only READ inside the loop.
 *   - Ranking (qsort of ~20k scores, ~3% of run time) stays sequential. That serial part
 *     limits the achievable speedup (Amdahl's law) and is reported as rank_s.
 *
 * Scheduling: genes cost almost the same, so static is expected to be best.
 * --schedule {static,dynamic,guided} and --chunk are exposed so this can be measured.
 * With dynamic and a tiny chunk, neighbouring scores[] entries written by different
 * threads share cache lines ("false sharing") - an experiment worth showing.
 *
 * Timing: omp_get_wtime() (wall clock), same boundaries as the sequential version.
 */
#include <omp.h>

#include "../common/mi_core.h"

static void score_all_omp(const Dataset *ds, double *scores) {
    int G = ds->n_genes, N = ds->n_samples, C = ds->n_classes, B = ds->n_bins;
    const float *X = ds->X;
    const int *y = ds->y;
#pragma omp parallel for schedule(runtime) default(none) shared(X, y, scores) firstprivate(G, N, C, B)
    for (int j = 0; j < G; j++)
        scores[j] = gene_mi(X + (size_t)j * (size_t)N, y, N, C, B);
}

static int set_schedule(const char *name, int chunk) {
    omp_sched_t kind;
    if (strcmp(name, "static") == 0) kind = omp_sched_static;
    else if (strcmp(name, "dynamic") == 0) kind = omp_sched_dynamic;
    else if (strcmp(name, "guided") == 0) kind = omp_sched_guided;
    else { fprintf(stderr, "unknown schedule '%s' (static|dynamic|guided)\n", name); return -1; }
    omp_set_schedule(kind, chunk);   /* chunk 0 = implementation default */
    return 0;
}

int main(int argc, char **argv) {
    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/omp");
    const char *sched = arg_str(argc, argv, "--schedule", "static");
    int k       = atoi(arg_str(argc, argv, "--k", "100"));
    int bins    = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps    = atoi(arg_str(argc, argv, "--reps", "5"));
    int scale   = atoi(arg_str(argc, argv, "--scale", "1"));
    int chunk   = atoi(arg_str(argc, argv, "--chunk", "0"));
    int threads = atoi(arg_str(argc, argv, "--threads", "0"));   /* 0 = OMP_NUM_THREADS / all */
    if (k < 1 || reps < 1 || scale < 1 || chunk < 0 || threads < 0) {
        fprintf(stderr, "invalid argument (k, reps, scale >= 1; chunk, threads >= 0)\n"); return 1;
    }
    if (threads > 0) omp_set_num_threads(threads);
    if (set_schedule(sched, chunk) != 0) return 1;

    int actual = 1;                  /* thread count really used (never trust the request) */
#pragma omp parallel
    {
#pragma omp single
        actual = omp_get_num_threads();
    }

    Dataset ds;
    double t0 = omp_get_wtime();
    if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) return 1;
    double load_s = omp_get_wtime() - t0;
    if (replicate_genes(&ds, scale) != 0) return 1;

    printf("INFO,impl=openmp,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d,threads=%d,schedule=%s,chunk=%d\n",
           ds.n_genes, ds.n_samples, ds.n_classes, ds.n_bins, k, ds.scale, actual, sched, chunk);

    double *scores = (double *)malloc((size_t)ds.n_genes * sizeof(double));
    Scored *ranked = NULL;

    /* untimed warm-up (also starts the thread team) */
    score_all_omp(&ds, scores);
    ranked = rank_genes(scores, ds.n_genes);

    for (int r = 1; r <= reps; r++) {
        free(ranked);
        ranked = NULL;
        double a = omp_get_wtime();
        score_all_omp(&ds, scores);
        double b = omp_get_wtime();
        ranked = rank_genes(scores, ds.n_genes);
        double c = omp_get_wtime();
        printf("RESULT,openmp,threads=%d,procs=1,rep=%d,score_s=%.6f,rank_s=%.6f,selection_s=%.6f\n",
               actual, r, b - a, c - b, c - a);
    }

    char path[1024];
    int ok1 = 0;
    if (ds.scale == 1) {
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
