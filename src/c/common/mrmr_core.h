/*
 * mrmr_core.h - shared code for the sequential, OpenMP and MPI(+OpenMP) mRMR programs.
 *
 * mRMR (minimum Redundancy Maximum Relevance, Peng et al. 2005), "MID" form, greedy:
 *   - relevance  rel(g)   = I(gene g ; class)                       (same MI as mi_core.h)
 *   - redundancy red(g,S) = (1/|S|) * sum_{s in S} I(gene g ; gene s)
 *   - first gene  : argmax rel
 *   - step t >= 1 : pick the unselected gene with the largest   rel(g) - red(g,S)
 *
 * Why it is a good HPC workload: every step needs the mutual information between the newly
 * selected gene and ALL remaining genes (G pair scores per step, K steps), so the work is
 * O(K * G * N) instead of O(G * N), and the steps are inherently sequential (step t+1 needs
 * the answer of step t). Inside one step the genes are independent.
 *
 * DETERMINISM (so that all implementations give identical output):
 *   - Every gene is discretised once into B equal-width bins (same rule as mi_core.h).
 *   - red(g) is accumulated gene by gene in the same step order everywhere, so each gene's
 *     score is bit-identical no matter how the genes are split over threads or processes.
 *   - The winner is the largest score; ties go to the LOWER gene index (a total order),
 *     so the parallel reductions cannot change the result.
 */
#ifndef MRMR_CORE_H
#define MRMR_CORE_H

#include <float.h>
#include <limits.h>

/* mi_core.h also holds helpers (ranking, score files) that the mRMR programs do not use */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "mi_core.h"
#pragma GCC diagnostic pop

typedef struct {
    double score;
    int idx;            /* global gene index, -1 = none */
} Cand;

/* is (s, i) better than the current best (bs, bi)?  larger score, then smaller index */
static inline int cand_better(double s, int i, double bs, int bi) {
    if (bi < 0) return 1;
    if (s > bs) return 1;
    if (s < bs) return 0;
    return i < bi;
}

/* discretise one gene into bins 0..B-1 (identical rule to gene_mi in mi_core.h) */
static void bin_gene(const float *col, int N, int B, uint8_t *out) {
    double mn = (double)col[0], mx = (double)col[0];
    for (int i = 1; i < N; i++) {
        double v = (double)col[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (!(mx > mn)) { memset(out, 0, (size_t)N); return; }      /* constant gene */
    double width = (mx - mn) / (double)B;
    for (int i = 0; i < N; i++) {
        int b = (int)floor(((double)col[i] - mn) / width);
        if (b >= B) b = B - 1;
        if (b < 0) b = 0;
        out[i] = (uint8_t)b;
    }
}

/* mutual information (nats) from an R x Cc table of counts, same arithmetic as gene_mi */
static double mi_from_joint(const int *joint, int R, int Cc, int N) {
    int nr[MAX_BINS], nc[MAX_BINS];
    memset(nr, 0, sizeof(nr));
    memset(nc, 0, sizeof(nc));
    for (int r = 0; r < R; r++)
        for (int c = 0; c < Cc; c++) {
            nr[r] += joint[r * Cc + c];
            nc[c] += joint[r * Cc + c];
        }
    double mi = 0.0;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < Cc; c++) {
            int nrc = joint[r * Cc + c];
            if (nrc > 0)
                mi += ((double)nrc / (double)N) *
                      log(((double)nrc * (double)N) / ((double)nr[r] * (double)nc[c]));
        }
    return mi;
}

/* relevance: I(binned gene ; class) */
static double mi_gene_class(const uint8_t *bins, const int *y, int N, int C, int B) {
    int joint[MAX_BINS * MAX_BINS];
    memset(joint, 0, sizeof(int) * (size_t)B * (size_t)C);
    for (int i = 0; i < N; i++) joint[bins[i] * C + y[i]]++;
    return mi_from_joint(joint, B, C, N);
}

/* redundancy: I(binned gene a ; binned gene b) */
static double mi_gene_gene(const uint8_t *a, const uint8_t *b, int N, int B) {
    int joint[MAX_BINS * MAX_BINS];
    memset(joint, 0, sizeof(int) * (size_t)B * (size_t)B);
    for (int i = 0; i < N; i++) joint[a[i] * B + b[i]]++;
    return mi_from_joint(joint, B, B, N);
}

/*
 * One mRMR step over the local genes [lo, hi) (local indices; global index = gbase + local).
 *   bins : bin vectors of the local genes, local-gene-major (N bytes per gene)
 *   rel  : relevance of the local genes        red : running redundancy sums (updated here)
 *   sel  : 1 if the local gene is already selected
 *   t    : number of genes selected so far     last: bin vector of the gene selected at step t-1
 * Updates red[] for unselected genes, scores them and keeps the best candidate in *best.
 */
static void mrmr_scan(const uint8_t *bins, int N, int B, int gbase, int lo, int hi,
                      const double *rel, double *red, const unsigned char *sel,
                      int t, const uint8_t *last, Cand *best) {
    for (int j = lo; j < hi; j++) {
        if (sel[j]) continue;
        double score;
        if (t == 0) {
            score = rel[j];
        } else {
            red[j] += mi_gene_gene(bins + (size_t)j * (size_t)N, last, N, B);
            score = rel[j] - red[j] / (double)t;
        }
        if (cand_better(score, gbase + j, best->score, best->idx)) {
            best->score = score;
            best->idx = gbase + j;
        }
    }
}

/* writes rank, gene_index, gene_id, relevance, mrmr score at the moment of selection */
static int write_mrmr_csv(const char *path, const Dataset *ds, const int *order,
                          const double *rel_sel, const double *score_sel, int k) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return -1; }
    fprintf(f, "rank,gene_index,gene_id,relevance_nats,mrmr_score\n");
    for (int t = 0; t < k; t++)
        fprintf(f, "%d,%d,%s,%.17g,%.17g\n", t + 1, order[t], ds->gene_ids[order[t]],
                rel_sel[t], score_sel[t]);
    fclose(f);
    return 0;
}

#endif
