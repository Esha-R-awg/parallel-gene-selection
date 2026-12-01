/*
 * mrmr_omp.c - OpenMP mRMR (MID) gene selection. Same algorithm and output as mrmr_seq.c.
 *
 * Parallel design: the K greedy steps stay sequential (step t+1 needs the winner of step t),
 * but inside each step the genes are independent. Each step opens ONE parallel region; every
 * thread owns a fixed contiguous block of genes (the same block every step, which keeps that
 * block's bin vectors in its cache), updates the redundancy of its genes, finds its best
 * candidate, and the thread-local winners are combined with a deterministic rule
 * (larger score, then lower gene index), so the result does not depend on the thread count.
 *
 * Usage: bin/mrmr_omp --threads 4 --k 50 --bins 10 --reps 3 --out results/selected_genes/mrmr_omp
 *        (--threads 0 = OMP_NUM_THREADS / all)
 */
#include <omp.h>

#include "../common/mrmr_core.h"

int main(int argc, char **argv) {
    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/mrmr_omp");
    int k       = atoi(arg_str(argc, argv, "--k", "50"));
    int bins    = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps    = atoi(arg_str(argc, argv, "--reps", "3"));
    int scale   = atoi(arg_str(argc, argv, "--scale", "1"));
    int threads = atoi(arg_str(argc, argv, "--threads", "0"));
    if (k < 1 || reps < 1 || scale < 1 || threads < 0) { fprintf(stderr, "bad arguments\n"); return 1; }
    if (threads > 0) omp_set_num_threads(threads);
    threads = omp_get_max_threads();

    Dataset ds;
    double t0 = now_sec();
    if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) return 1;
    double load_s = now_sec() - t0;
    if (replicate_genes(&ds, scale) != 0) return 1;
    const int G = ds.n_genes, N = ds.n_samples, C = ds.n_classes, B = ds.n_bins;
    if (k > G) k = G;

    printf("INFO,impl=mrmr_openmp,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d,threads=%d\n",
           G, N, C, B, k, ds.scale, threads);

    uint8_t *bv = (uint8_t *)malloc((size_t)G * (size_t)N);
    double *rel = (double *)malloc((size_t)G * sizeof(double));
    double *red = (double *)malloc((size_t)G * sizeof(double));
    unsigned char *sel = (unsigned char *)malloc((size_t)G);
    int *order = (int *)malloc((size_t)k * sizeof(int));
    double *rel_sel = (double *)malloc((size_t)k * sizeof(double));
    double *score_sel = (double *)malloc((size_t)k * sizeof(double));

    for (int rep = 0; rep <= reps; rep++) {          /* rep 0 = untimed warm-up */
        double a = now_sec();
        #pragma omp parallel for schedule(static)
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
            #pragma omp parallel default(none) shared(best, bv, rel, red, sel, last) firstprivate(N, B, G, t)
            {
                int nth = omp_get_num_threads(), tid = omp_get_thread_num();
                int lo = (int)((long long)G * tid / nth);
                int hi = (int)((long long)G * (tid + 1) / nth);
                Cand mine = {0.0, -1};
                mrmr_scan(bv, N, B, 0, lo, hi, rel, red, sel, t, last, &mine);
                #pragma omp critical
                {
                    if (mine.idx >= 0 && cand_better(mine.score, mine.idx, best.score, best.idx))
                        best = mine;
                }
            }
            order[t] = best.idx;
            score_sel[t] = best.score;
            rel_sel[t] = rel[best.idx];
            sel[best.idx] = 1;
            last = bv + (size_t)best.idx * (size_t)N;
        }
        double c = now_sec();
        if (rep > 0)
            printf("RESULT,mrmr_openmp,threads=%d,procs=1,rep=%d,bin_s=%.6f,select_s=%.6f,total_s=%.6f\n",
                   threads, rep, b - a, c - b, c - a);
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s_topk.csv", out);
    if (write_mrmr_csv(path, &ds, order, rel_sel, score_sel, k) != 0) return 1;
    printf("INFO,load_s=%.6f,peak_rss_mb=%.1f,topk_rows_written=%d\n", load_s, peak_rss_mb(), k);

    free(bv); free(rel); free(red); free(sel); free(order); free(rel_sel); free(score_sel);
    free_dataset(&ds);
    return 0;
}
