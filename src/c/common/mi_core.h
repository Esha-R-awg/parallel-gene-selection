/*
 * mi_core.h - shared code for the sequential, OpenMP and MPI versions.
 *
 * ALL three implementations include this file, so they are guaranteed to
 * perform the same logical computation. Only the loop that calls gene_mi()
 * for every gene differs between versions.
 *
 * Mutual-information definition (documented, fixed for all versions):
 *   1. For each gene, take its values over the TRAINING samples.
 *   2. Discretise into B equal-width bins between that gene's min and max:
 *          width = (max - min) / B
 *          bin   = floor((x - min) / width), clamped to [0, B-1]
 *      (a constant gene, max == min, gets MI = 0)
 *   3. Build the joint count table n(bin, class) and compute, in nats:
 *          I = sum_{b,c} p(b,c) * ln( p(b,c) / (p(b) p(c)) )
 *            = sum_{b,c} (n_bc/N) * ln( n_bc * N / (n_b * n_c) )
 *
 * Binary input format (little-endian, produced by prepare_data.py):
 *   X file : int32 n_genes, int32 n_samples, then n_genes*n_samples float32,
 *            GENE-MAJOR (all samples of gene 0, then gene 1, ...).
 *   y file : int32 n_samples, then n_samples int32 class labels (0..C-1).
 */
#ifndef MI_CORE_H
#define MI_CORE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define MAX_BINS 64
#define MAX_CLASSES 16

typedef struct {
    int n_genes;
    int n_samples;
    int n_classes;
    int n_bins;
    float *X;          /* n_genes * n_samples, gene-major */
    int *y;            /* n_samples */
    char *id_buf;      /* all gene ids, '\0' separated */
    char **gene_ids;   /* n_genes pointers into id_buf */
    int scale;         /* 1 = real data; S>1 = SYNTHETIC replicated workload (see below) */
    int base_genes;    /* number of real genes before replication */
} Dataset;

typedef struct {
    int idx;
    double score;
} Scored;

/* ---------- command-line helper: value following --name, or a default ---------- */
static const char *arg_str(int argc, char **argv, const char *name, const char *def) {
    for (int i = 1; i < argc - 1; i++)
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return def;
}

/* ---------- timing ---------- */
static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline double peak_rss_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0; /* Linux reports KiB */
}

/* ---------- loading ---------- */
static int load_dataset(const char *xpath, const char *ypath, const char *gpath,
                        int n_bins, Dataset *ds) {
    memset(ds, 0, sizeof(*ds));
    if (n_bins < 2 || n_bins > MAX_BINS) {
        fprintf(stderr, "bins must be in [2, %d]\n", MAX_BINS);
        return -1;
    }
    ds->n_bins = n_bins;

    FILE *fx = fopen(xpath, "rb");
    if (!fx) { fprintf(stderr, "cannot open %s\n", xpath); return -1; }
    int32_t hdr[2];
    if (fread(hdr, sizeof(int32_t), 2, fx) != 2 || hdr[0] <= 0 || hdr[1] <= 0) {
        fprintf(stderr, "bad header in %s\n", xpath); fclose(fx); return -1;
    }
    ds->n_genes = hdr[0];
    ds->n_samples = hdr[1];
    size_t total = (size_t)ds->n_genes * (size_t)ds->n_samples;
    ds->X = (float *)malloc(total * sizeof(float));
    if (!ds->X || fread(ds->X, sizeof(float), total, fx) != total) {
        fprintf(stderr, "failed reading matrix from %s\n", xpath); fclose(fx); return -1;
    }
    fclose(fx);

    FILE *fy = fopen(ypath, "rb");
    if (!fy) { fprintf(stderr, "cannot open %s\n", ypath); return -1; }
    int32_t ny;
    if (fread(&ny, sizeof(int32_t), 1, fy) != 1 || ny != ds->n_samples) {
        fprintf(stderr, "label count does not match sample count\n"); fclose(fy); return -1;
    }
    ds->y = (int *)malloc((size_t)ny * sizeof(int));
    if (!ds->y || fread(ds->y, sizeof(int32_t), (size_t)ny, fy) != (size_t)ny) {
        fprintf(stderr, "failed reading labels\n"); fclose(fy); return -1;
    }
    fclose(fy);

    int maxc = 0;
    for (int i = 0; i < ny; i++) {
        if (ds->y[i] < 0) { fprintf(stderr, "negative class label\n"); return -1; }
        if (ds->y[i] > maxc) maxc = ds->y[i];
    }
    ds->n_classes = maxc + 1;
    if (ds->n_classes > MAX_CLASSES) {
        fprintf(stderr, "too many classes (max %d)\n", MAX_CLASSES); return -1;
    }

    /* gene ids: one per line */
    FILE *fg = fopen(gpath, "rb");
    if (!fg) { fprintf(stderr, "cannot open %s\n", gpath); return -1; }
    fseek(fg, 0, SEEK_END);
    long sz = ftell(fg);
    fseek(fg, 0, SEEK_SET);
    ds->id_buf = (char *)malloc((size_t)sz + 2);
    if (!ds->id_buf || fread(ds->id_buf, 1, (size_t)sz, fg) != (size_t)sz) {
        fprintf(stderr, "failed reading gene ids\n"); fclose(fg); return -1;
    }
    fclose(fg);
    ds->id_buf[sz] = '\n';
    ds->id_buf[sz + 1] = '\0';
    ds->gene_ids = (char **)malloc((size_t)ds->n_genes * sizeof(char *));
    int g = 0;
    char *p = ds->id_buf;
    while (*p && g < ds->n_genes) {
        ds->gene_ids[g++] = p;
        while (*p && *p != '\n') p++;
        if (*p == '\n') { if (p > ds->id_buf && p[-1] == '\r') p[-1] = '\0'; *p++ = '\0'; }
    }
    if (g != ds->n_genes) {
        fprintf(stderr, "gene id count (%d) != n_genes (%d)\n", g, ds->n_genes); return -1;
    }
    ds->scale = 1;
    ds->base_genes = ds->n_genes;
    return 0;
}

/*
 * SUPPLEMENTARY SCALING WORKLOAD (synthetic - NOT additional real data).
 * Repeats the gene matrix S times in memory so the amount of computation grows S-fold
 * while the real dataset stays untouched. Used only to study how run time scales with
 * workload size. Replicated genes reuse the original gene ids, and the full score file
 * is not written for scaled runs. Results from scale > 1 must be labelled synthetic.
 */
static int replicate_genes(Dataset *ds, int S) {
    if (S <= 1) return 0;
    size_t per = (size_t)ds->n_genes * (size_t)ds->n_samples;
    float *nx = (float *)malloc(per * (size_t)S * sizeof(float));
    char **ng = (char **)malloc((size_t)ds->n_genes * (size_t)S * sizeof(char *));
    if (!nx || !ng) { fprintf(stderr, "not enough memory for --scale %d\n", S); free(nx); free(ng); return -1; }
    for (int s = 0; s < S; s++) {
        memcpy(nx + (size_t)s * per, ds->X, per * sizeof(float));
        for (int j = 0; j < ds->n_genes; j++) ng[(size_t)s * ds->n_genes + j] = ds->gene_ids[j];
    }
    free(ds->X); free(ds->gene_ids);
    ds->X = nx; ds->gene_ids = ng;
    ds->n_genes *= S;
    ds->scale = S;
    return 0;
}

static void free_dataset(Dataset *ds) {
    free(ds->X); free(ds->y); free(ds->id_buf); free(ds->gene_ids);
    memset(ds, 0, sizeof(*ds));
}

/* ---------- the unit of work: score ONE gene ---------- */
static double gene_mi(const float *col, const int *y, int N, int C, int B) {
    double mn = (double)col[0], mx = (double)col[0];
    for (int i = 1; i < N; i++) {
        double v = (double)col[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (!(mx > mn)) return 0.0;               /* constant gene */
    double width = (mx - mn) / (double)B;

    int joint[MAX_BINS * MAX_CLASSES];
    memset(joint, 0, sizeof(int) * (size_t)B * (size_t)C);
    for (int i = 0; i < N; i++) {
        int b = (int)floor(((double)col[i] - mn) / width);
        if (b >= B) b = B - 1;
        if (b < 0) b = 0;
        joint[b * C + y[i]]++;
    }

    int nb[MAX_BINS], nc[MAX_CLASSES];
    memset(nb, 0, sizeof(nb));
    memset(nc, 0, sizeof(nc));
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            nb[b] += joint[b * C + c];
            nc[c] += joint[b * C + c];
        }

    double mi = 0.0;
    for (int b = 0; b < B; b++)
        for (int c = 0; c < C; c++) {
            int nbc = joint[b * C + c];
            if (nbc > 0)
                mi += ((double)nbc / (double)N) *
                      log(((double)nbc * (double)N) / ((double)nb[b] * (double)nc[c]));
        }
    return mi;
}

/* Score genes [start, end) into scores[start..end-1]. Sequential building block. */
static inline void score_range(const Dataset *ds, int start, int end, double *scores) {
    for (int j = start; j < end; j++)
        scores[j] = gene_mi(ds->X + (size_t)j * ds->n_samples, ds->y,
                            ds->n_samples, ds->n_classes, ds->n_bins);
}

/* ---------- deterministic ranking: score DESC, then gene index ASC ---------- */
static int cmp_scored(const void *a, const void *b) {
    const Scored *x = (const Scored *)a, *y = (const Scored *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    if (x->idx < y->idx) return -1;
    if (x->idx > y->idx) return 1;
    return 0;
}

static Scored *rank_genes(const double *scores, int n_genes) {
    Scored *r = (Scored *)malloc((size_t)n_genes * sizeof(Scored));
    for (int j = 0; j < n_genes; j++) { r[j].idx = j; r[j].score = scores[j]; }
    qsort(r, (size_t)n_genes, sizeof(Scored), cmp_scored);
    return r;
}

/* ---------- output ---------- */
static int write_scores_csv(const char *path, const Dataset *ds, const double *scores) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return -1; }
    fprintf(f, "gene_index,gene_id,mi_nats\n");
    for (int j = 0; j < ds->n_genes; j++)
        fprintf(f, "%d,%s,%.17g\n", j, ds->gene_ids[j], scores[j]);
    fclose(f);
    return 0;
}

/* writes min(K, n_genes) rows; returns number of rows written or -1 */
static int write_topk_csv(const char *path, const Dataset *ds, const Scored *ranked, int k) {
    if (k > ds->n_genes) k = ds->n_genes;
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return -1; }
    fprintf(f, "rank,gene_index,gene_id,mi_nats\n");
    for (int r = 0; r < k; r++)
        fprintf(f, "%d,%d,%s,%.17g\n", r + 1, ranked[r].idx, ds->gene_ids[ranked[r].idx],
                ranked[r].score);
    fclose(f);
    return k;
}

#endif /* MI_CORE_H */
