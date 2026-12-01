/*
 * mrmr_mpi.c - MPI mRMR (MID) gene selection, optionally HYBRID (MPI processes + OpenMP threads).
 * Same algorithm and output as mrmr_seq.c.
 *
 * Parallel design: the genes are split into contiguous blocks, one per process (same block rule
 * as mi_mpi.c). Every process loads the data (replicate mode) but bins and scores ONLY its own
 * block, so memory per process shrinks with more processes. For each of the K greedy steps:
 *   1. every process updates the redundancy of its own genes with the previously selected gene
 *      and finds its best local candidate (with --threads T > 1 this scan is split over T
 *      OpenMP threads inside the process = hybrid MPI+OpenMP);
 *   2. MPI_Allreduce(MPI_MAXLOC) picks the global winner (largest score, ties to the lower gene
 *      index, which is exactly the sequential rule);
 *   3. the owner of the winner broadcasts its N-byte bin vector (MPI_Bcast) - the only data
 *      that has to travel.
 * Each step therefore costs one Allreduce plus one Bcast of N bytes, which is what limits
 * scaling when the per-step computation is small: comm_s reports that time.
 *
 * Usage: mpirun -np 4 bin/mrmr_mpi --threads 1 --k 50 --bins 10 --reps 3 --out <prefix>
 * Only process 0 prints RESULT lines and writes the output file.
 */
#include <limits.h>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/mrmr_core.h"

static void fail(int rank, const char *msg) {
    if (rank == 0) fprintf(stderr, "ERROR: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

typedef struct { double v; int i; } ValIdx;       /* layout expected by MPI_DOUBLE_INT */

int main(int argc, char **argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/mrmr_mpi");
    int k       = atoi(arg_str(argc, argv, "--k", "50"));
    int bins    = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps    = atoi(arg_str(argc, argv, "--reps", "3"));
    int scale   = atoi(arg_str(argc, argv, "--scale", "1"));
    int threads = atoi(arg_str(argc, argv, "--threads", "1"));
    if (k < 1 || reps < 1 || scale < 1 || threads < 1) fail(rank, "bad arguments");
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    if (threads > 1) fail(rank, "built without OpenMP: --threads must be 1");
#endif

    /* ---------- load (every process), partition ---------- */
    Dataset ds;
    double t0 = MPI_Wtime();
    if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) fail(rank, "could not load dataset");
    if (replicate_genes(&ds, scale) != 0) fail(rank, "could not build scaled workload");
    double load_s = MPI_Wtime() - t0;
    const int G = ds.n_genes, N = ds.n_samples, C = ds.n_classes, B = ds.n_bins;
    if (k > G) k = G;

    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    for (int r = 0, off = 0; r < size; r++) {
        counts[r] = G / size + (r < G % size ? 1 : 0);
        displs[r] = off;
        off += counts[r];
    }
    const int my_count = counts[rank], gbase = displs[rank];

    if (rank == 0)
        printf("INFO,impl=mrmr_mpi,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d,procs=%d,threads=%d\n",
               G, N, C, B, k, ds.scale, size, threads);

    uint8_t *bv = (uint8_t *)malloc(((size_t)my_count * (size_t)N) + 1);
    double *rel = (double *)malloc(((size_t)my_count + 1) * sizeof(double));
    double *red = (double *)malloc(((size_t)my_count + 1) * sizeof(double));
    unsigned char *sel = (unsigned char *)malloc((size_t)my_count + 1);
    uint8_t *last = (uint8_t *)malloc((size_t)N);
    int *order = (int *)malloc((size_t)k * sizeof(int));
    double *score_sel = (double *)malloc((size_t)k * sizeof(double));
    double *rel_part = (double *)malloc((size_t)k * sizeof(double));   /* non-zero only at the owner */
    double *rel_sel = (rank == 0) ? (double *)malloc((size_t)k * sizeof(double)) : NULL;

    for (int rep = 0; rep <= reps; rep++) {          /* rep 0 = untimed warm-up */
        MPI_Barrier(comm);
        double a = MPI_Wtime();
        #pragma omp parallel for schedule(static) if (threads > 1)
        for (int j = 0; j < my_count; j++) {
            bin_gene(ds.X + (size_t)(gbase + j) * (size_t)N, N, B, bv + (size_t)j * (size_t)N);
            rel[j] = mi_gene_class(bv + (size_t)j * (size_t)N, ds.y, N, C, B);
        }
        MPI_Barrier(comm);
        double b = MPI_Wtime();
        memset(red, 0, ((size_t)my_count + 1) * sizeof(double));
        memset(sel, 0, (size_t)my_count + 1);
        memset(rel_part, 0, (size_t)k * sizeof(double));
        double comm_s = 0.0;

        for (int t = 0; t < k; t++) {
            Cand best = {0.0, -1};
            if (threads > 1) {
                #pragma omp parallel default(none) shared(best, bv, rel, red, sel, last) \
                        firstprivate(N, B, my_count, gbase, t)
                {
#ifdef _OPENMP
                    int nth = omp_get_num_threads(), tid = omp_get_thread_num();
#else
                    int nth = 1, tid = 0;
#endif
                    int lo = (int)((long long)my_count * tid / nth);
                    int hi = (int)((long long)my_count * (tid + 1) / nth);
                    Cand mine = {0.0, -1};
                    mrmr_scan(bv, N, B, gbase, lo, hi, rel, red, sel, t, last, &mine);
                    #pragma omp critical
                    {
                        if (mine.idx >= 0 && cand_better(mine.score, mine.idx, best.score, best.idx))
                            best = mine;
                    }
                }
            } else {
                mrmr_scan(bv, N, B, gbase, 0, my_count, rel, red, sel, t, last, &best);
            }

            double c0 = MPI_Wtime();
            ValIdx in, win;
            in.v = (best.idx >= 0) ? best.score : -DBL_MAX;
            in.i = (best.idx >= 0) ? best.idx : INT_MAX;
            MPI_Allreduce(&in, &win, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm);
            int g = win.i, owner = 0;
            while (owner + 1 < size && g >= displs[owner + 1]) owner++;
            if (rank == owner) {
                memcpy(last, bv + (size_t)(g - gbase) * (size_t)N, (size_t)N);
                sel[g - gbase] = 1;
                rel_part[t] = rel[g - gbase];
            }
            MPI_Bcast(last, N, MPI_UNSIGNED_CHAR, owner, comm);
            comm_s += MPI_Wtime() - c0;
            order[t] = g;
            score_sel[t] = win.v;
        }
        double c = MPI_Wtime();
        double mine_comm = comm_s, comm_max = 0.0;
        MPI_Reduce(&mine_comm, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        if (rep == reps) MPI_Reduce(rel_part, rel_sel, k, MPI_DOUBLE, MPI_SUM, 0, comm);
        if (rank == 0 && rep > 0)
            printf("RESULT,mrmr_mpi,threads=%d,procs=%d,rep=%d,bin_s=%.6f,select_s=%.6f,total_s=%.6f,comm_s=%.6f\n",
                   threads, size, rep, b - a, c - b, c - a, comm_max);
    }

    double rss = peak_rss_mb(), rss_max = 0.0;
    MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    int status = 0;
    if (rank == 0) {
        char path[1024];
        snprintf(path, sizeof(path), "%s_topk.csv", out);
        if (write_mrmr_csv(path, &ds, order, rel_sel, score_sel, k) != 0) status = 1;
        printf("INFO,load_s=%.6f,peak_rss_mb_max=%.1f,topk_rows_written=%d\n", load_s, rss_max, k);
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, comm);

    free(bv); free(rel); free(red); free(sel); free(last); free(order); free(score_sel);
    free(rel_part); free(rel_sel); free(counts); free(displs);
    free_dataset(&ds);
    MPI_Finalize();
    return status;
}
