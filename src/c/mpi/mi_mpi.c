/*
 * mi_mpi.c - MPI (message-passing) version of mutual-information gene selection.
 *
 * Same logical computation as mi_seq.c / mi_omp.c: every gene is scored by the SAME
 * gene_mi() from mi_core.h, so scores must be bit-for-bit identical to the sequential ones.
 *
 * Build:  mpicc -O2 -Wall -Wextra -std=gnu11 src/c/mpi/mi_mpi.c -o bin/mi_mpi -lm
 * Run:    mpirun -np 4 bin/mi_mpi --dist replicate --k 100 --bins 10 --reps 5 \
 *                 --out results/selected_genes/mpi_p4
 *
 * HOW THE WORK IS SPLIT (block distribution)
 *   G genes, P processes. Process r gets counts[r] = G/P (+1 for the first G%P processes)
 *   CONSECUTIVE genes starting at displs[r]. Works when G is not divisible by P, and when
 *   P > G (some processes simply get 0 genes).
 *
 * TWO WAYS TO GET THE DATA TO THE PROCESSES (--dist)
 *   replicate : every process reads the files itself (needs the files on every machine);
 *               only gene INDICES are divided. No data communication.
 *   scatter   : only process 0 reads the files. It MPI_Bcast's the labels and
 *               MPI_Scatterv's each process its own block of the matrix.
 *               Only process 0 needs the files; costs scatter_s of communication.
 *
 * COMMUNICATION IN THE TIMED REGION (per repetition)
 *   1. MPI_Barrier           - all processes start together
 *   2. local scoring         - each process scores ITS genes (no communication)
 *   3. MPI_Gatherv           - scores of all blocks are collected at process 0, in gene order
 *   4. ranking at process 0  - same deterministic rule as the other versions
 *
 * TIMING BOUNDARIES (reported by process 0)
 *   score_s     : MAX over processes of local scoring time (the slowest process decides)
 *   score_min_s : MIN over processes (max - min shows load imbalance)
 *   gather_s    : time of MPI_Gatherv at process 0 (includes waiting for the slowest process)
 *   rank_s      : sorting at process 0
 *   selection_s : wall time at process 0 from the barrier to the end of ranking
 *                 = scoring + gather + ranking  (comparable with the other versions)
 *   scatter_s   : one-off data distribution time (0 for --dist replicate), NOT in selection_s
 *   load_s      : file reading at process 0, NOT in selection_s
 *   MPI start-up and total run time are measured outside the program by the benchmark runner.
 *   One untimed warm-up repetition is done first.
 *
 * Only process 0 prints RESULT lines and writes the output files.
 */
#include <limits.h>
#include <mpi.h>

#include "../common/mi_core.h"

static void fail(int rank, const char *msg) {
    if (rank == 0) fprintf(stderr, "ERROR: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

/* score `count` consecutive genes stored contiguously in Xb (gene-major) */
static void score_block(const float *Xb, const int *y, int N, int C, int B, int count, double *out) {
    for (int i = 0; i < count; i++)
        out[i] = gene_mi(Xb + (size_t)i * (size_t)N, y, N, C, B);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    /* every process parses the same arguments */
    const char *xpath = arg_str(argc, argv, "--x", "data/processed/train_X.bin");
    const char *ypath = arg_str(argc, argv, "--y", "data/processed/train_y.bin");
    const char *gpath = arg_str(argc, argv, "--genes", "data/processed/genes.txt");
    const char *out   = arg_str(argc, argv, "--out", "results/selected_genes/mpi");
    const char *dist  = arg_str(argc, argv, "--dist", "replicate");
    int k     = atoi(arg_str(argc, argv, "--k", "100"));
    int bins  = atoi(arg_str(argc, argv, "--bins", "10"));
    int reps  = atoi(arg_str(argc, argv, "--reps", "5"));
    int scale = atoi(arg_str(argc, argv, "--scale", "1"));
    if (k < 1 || reps < 1 || scale < 1) fail(rank, "k, reps and scale must be >= 1");
    int scatter = (strcmp(dist, "scatter") == 0);
    if (!scatter && strcmp(dist, "replicate") != 0) fail(rank, "--dist must be replicate or scatter");

    /* ---------- 1. load ---------- */
    Dataset ds;
    memset(&ds, 0, sizeof(ds));
    double load_s = 0.0;
    int meta[4] = {0, 0, 0, 0};                /* G, N, C, B */
    int loads = (!scatter) || (rank == 0);     /* who reads the files */
    if (loads) {
        double t0 = MPI_Wtime();
        if (load_dataset(xpath, ypath, gpath, bins, &ds) != 0) fail(rank, "could not load dataset");
        load_s = MPI_Wtime() - t0;
        if (replicate_genes(&ds, scale) != 0) fail(rank, "could not build scaled workload");
        meta[0] = ds.n_genes; meta[1] = ds.n_samples; meta[2] = ds.n_classes; meta[3] = ds.n_bins;
    }
    if (scatter) MPI_Bcast(meta, 4, MPI_INT, 0, comm);
    const int G = meta[0], N = meta[1], C = meta[2], B = meta[3];

    /* ---------- 2. partition genes into blocks ---------- */
    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    for (int r = 0, off = 0; r < size; r++) {
        counts[r] = G / size + (r < G % size ? 1 : 0);
        displs[r] = off;
        off += counts[r];
    }
    const int my_count = counts[rank];

    /* ---------- 3. get the data to every process ---------- */
    int *y = ds.y;
    const float *Xb = NULL;      /* this process's block of genes */
    float *Xlocal = NULL;
    double scatter_s = 0.0;
    if (!scatter) {
        Xb = ds.X + (size_t)displs[rank] * (size_t)N;
    } else {
        if (rank != 0) y = (int *)malloc((size_t)N * sizeof(int));
        int *sc = (int *)malloc((size_t)size * sizeof(int));
        int *sd = (int *)malloc((size_t)size * sizeof(int));
        for (int r = 0; r < size; r++) {
            long long c = (long long)counts[r] * N, d = (long long)displs[r] * N;
            if (c > INT_MAX || d > INT_MAX) fail(rank, "scatter too large for MPI int counts; use --dist replicate or a smaller --scale");
            sc[r] = (int)c; sd[r] = (int)d;
        }
        Xlocal = (float *)malloc(((size_t)my_count * (size_t)N + 1) * sizeof(float));
        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        MPI_Bcast(y, N, MPI_INT, 0, comm);
        MPI_Scatterv(rank == 0 ? ds.X : NULL, sc, sd, MPI_FLOAT,
                     Xlocal, sc[rank], MPI_FLOAT, 0, comm);
        MPI_Barrier(comm);
        double mine = MPI_Wtime() - t0;
        MPI_Reduce(&mine, &scatter_s, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        Xb = Xlocal;
        free(sc); free(sd);
        if (rank == 0) { free(ds.X); ds.X = NULL; }   /* process 0 keeps only its own block */
    }

    /* which machines are the processes on? (needed to document multi-laptop runs) */
    char host[MPI_MAX_PROCESSOR_NAME];
    int hl = 0;
    memset(host, 0, sizeof(host));
    MPI_Get_processor_name(host, &hl);
    char *allhosts = (rank == 0) ? (char *)malloc((size_t)size * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, allhosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, comm);

    if (rank == 0) {
        printf("INFO,impl=mpi,genes=%d,samples=%d,classes=%d,bins=%d,k=%d,scale=%d,procs=%d,dist=%s\n",
               G, N, C, B, k, scale, size, dist);
        printf("INFO,hosts=");
        for (int r = 0; r < size; r++) {
            const char *h = allhosts + (size_t)r * MPI_MAX_PROCESSOR_NAME;
            int seen = 0, cnt = 0;
            for (int q = 0; q < size; q++)
                if (strcmp(h, allhosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0) { if (q < r) seen = 1; cnt++; }
            if (!seen) printf("%s%s:%d", r ? ";" : "", h, cnt);
        }
        printf("\n");
        printf("INFO,genes_per_process=%d..%d\n", counts[size - 1], counts[0]);
    }

    /* ---------- 4. warm-up (rep 0, untimed) + timed repetitions ---------- */
    double *local_scores = (double *)malloc(((size_t)my_count + 1) * sizeof(double));
    double *all_scores = (rank == 0) ? (double *)malloc((size_t)G * sizeof(double)) : NULL;
    Scored *ranked = NULL;

    for (int rep = 0; rep <= reps; rep++) {
        if (rank == 0) { free(ranked); ranked = NULL; }

        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        score_block(Xb, y, N, C, B, my_count, local_scores);
        double t1 = MPI_Wtime();
        MPI_Gatherv(local_scores, my_count, MPI_DOUBLE,
                    all_scores, counts, displs, MPI_DOUBLE, 0, comm);
        double t2 = MPI_Wtime();
        double t3 = t2;
        if (rank == 0) { ranked = rank_genes(all_scores, G); t3 = MPI_Wtime(); }

        double mine = t1 - t0, smax = 0.0, smin = 0.0;
        MPI_Reduce(&mine, &smax, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(&mine, &smin, 1, MPI_DOUBLE, MPI_MIN, 0, comm);

        if (rank == 0 && rep > 0)
            printf("RESULT,mpi,threads=1,procs=%d,rep=%d,score_s=%.6f,rank_s=%.6f,selection_s=%.6f,"
                   "gather_s=%.6f,score_min_s=%.6f\n",
                   size, rep, smax, t3 - t2, t3 - t0, t2 - t1, smin);
    }

    /* ---------- 5. output (process 0) + resource usage ---------- */
    double rss = peak_rss_mb(), rss_max = 0.0, rss_sum = 0.0;
    MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&rss, &rss_sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

    int status = 0;
    if (rank == 0) {
        char path[1024];
        int ok1 = 0;
        if (scale == 1) {
            snprintf(path, sizeof(path), "%s_scores.csv", out);
            ok1 = write_scores_csv(path, &ds, all_scores);
        }
        snprintf(path, sizeof(path), "%s_topk.csv", out);
        int written = write_topk_csv(path, &ds, ranked, k);
        if (ok1 != 0 || written < 0) status = 1;
        printf("INFO,load_s=%.6f,scatter_s=%.6f,peak_rss_mb_max=%.1f,peak_rss_mb_sum=%.1f,topk_rows_written=%d\n",
               load_s, scatter_s, rss_max, rss_sum, written);
    }

    free(ranked); free(all_scores); free(allhosts);
    free(local_scores); free(Xlocal); free(counts); free(displs);
    if (scatter && rank != 0) free(y);
    if (loads) free_dataset(&ds);
    MPI_Finalize();
    return status;
}
