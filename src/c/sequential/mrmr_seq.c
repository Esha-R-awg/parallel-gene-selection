/*
 * mrmr_seq.c - SEQUENTIAL mRMR (MID) gene selection: the baseline T1 and the correctness
 * reference for the OpenMP and MPI(+OpenMP) versions. See ../common/mrmr_core.h.
 *
 * Usage:
 *   bin/mrmr_seq --x data/processed/train_X.bin --y data/processed/train_y.bin \
 *                --genes data/processed/genes.txt --k 50 --bins 10 --reps 3 \
 *                --out results/selected_genes/mrmr_seq [--scale 1]
 *
 * Timing (identical boundaries in the other versions):
 *   load_s   : reading the input files (not timed with the algorithm)
 *   bin_s    : discretising every gene + computing every gene's relevance   } timed,
 *   select_s : the K greedy steps                                           } repeated
 *   total_s  : bin_s + select_s    One untimed warm-up run comes first.
 *
 * Machine-readable lines start with "RESULT,".
 */
#include "../common/mrmr_core.h"

int main(int argc, char **argv) {
    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/mrmr_seq");
    int k     = atoi(arg_str(argc, argv, "--k", "50"));
    int bins  = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps  = atoi(arg_str(argc, argv, "--reps", "3"));
    int scale = atoi(arg_str(argc, argv, "--scale", "1"));
    if (k < 1 || reps < 1 || scale < 1) { fprintf(stderr, "k, reps and scale must be >= 1\n"); return 1; }

    Dataset ds;
    double t0 = now_sec();
    if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) return 1;
    double load_s = now_sec() - t0;
    if (replicate_genes(&ds, scale) != 0) return 1;
    const int G = ds.n_genes, N = ds.n_samples, C = ds.n_classes, B = ds.n_bins;
    if (k > G) k = G;

    printf("INFO,impl=mrmr_sequential,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d\n",
           G, N, C, B, k, ds.scale);

    uint8_t *bv = (uint8_t *)malloc((size_t)G * (size_t)N);
    double *rel = (double *)malloc((size_t)G * sizeof(double));
    double *red = (double *)malloc((size_t)G * sizeof(double));
    unsigned char *sel = (unsigned char *)malloc((size_t)G);
    int *order = (int *)malloc((size_t)k * sizeof(int));
    double *rel_sel = (double *)malloc((size_t)k * sizeof(double));
    double *score_sel = (double *)malloc((size_t)k * sizeof(double));

    for (int rep = 0; rep <= reps; rep++) {          /* rep 0 = untimed warm-up */
        double a = now_sec();
        for (int j = 0; j < G; j++) {
            bin_gene(ds.X + (size_t)j * (size_t)N, N, B, bv + (size_t)j * (size_t)N);
            rel[j] = mi_gene_class(bv + (size_t)j * (size_t)N, ds.y, N, C, B);
        }
        double b = now_sec();
        memset(red, 0, (size_t)G * sizeof(double));
        memset(sel, 0, (size_t)G);
        const uint8_t *last = NULL;
        for (int t = 0; t < k; t++) {
            Cand best = {0.0, -1};
            mrmr_scan(bv, N, B, 0, 0, G, rel, red, sel, t, last, &best);
            order[t] = best.idx;
            score_sel[t] = best.score;
            rel_sel[t] = rel[best.idx];
            sel[best.idx] = 1;
            last = bv + (size_t)best.idx * (size_t)N;
        }
        double c = now_sec();
        if (rep > 0)
            printf("RESULT,mrmr_sequential,threads=1,procs=1,rep=%d,bin_s=%.6f,select_s=%.6f,total_s=%.6f\n",
                   rep, b - a, c - b, c - a);
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s_topk.csv", out);
    if (write_mrmr_csv(path, &ds, order, rel_sel, score_sel, k) != 0) return 1;
    printf("INFO,load_s=%.6f,peak_rss_mb=%.1f,topk_rows_written=%d\n", load_s, peak_rss_mb(), k);

    free(bv); free(rel); free(red); free(sel); free(order); free(rel_sel); free(score_sel);
    free_dataset(&ds);
    return 0;
}
