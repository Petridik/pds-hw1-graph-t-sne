#include "data.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* Our parallel loop */
#define MAXT 256
typedef void (*body_t)(long i, int tid);

int    nthreads = 1;
body_t loop_body;            /* what to run for each i */
long   loop_n, loop_chunk;   /* range 0..loop_n-1, taken in chunks */
long   loop_next;            /* next unclaimed i, shared by the threads */

/* One thread: claim the next chunk, run it, repeat until none are left. */
void *worker(void *arg) {
    int tid = (int)(long)arg;
    while (1) {
        long a = __atomic_fetch_add(&loop_next, loop_chunk, __ATOMIC_RELAXED);
        if (a >= loop_n) {
            break;
        }
        long b = a + loop_chunk < loop_n ? a + loop_chunk : loop_n;
        for (long i = a; i < b; i++) {
            loop_body(i, tid);
        }
    }
    return NULL;
}

/* Run body(i, tid) for i = 0..n-1 on nthreads threads (the calling thread is tid 0). */
void parallel_for(long n, long chunk, body_t body) {
    pthread_t th[MAXT];
    loop_body = body;
    loop_n = n;
    loop_chunk = chunk;
    loop_next = 0;
    for (int t = 1; t < nthreads; t++) {
        pthread_create(&th[t], NULL, worker, (void *)(long)t);
    }
    worker((void *)0);
    for (int t = 1; t < nthreads; t++) {
        pthread_join(th[t], NULL);
    }
}

/* Partial sums of Z, one per thread. The 8-double stride puts every
 * thread's slot on its own 64-byte cache line (no false sharing). */
double zpart[MAXT * 8];

double sum_zpart(void) {
    double Z = 0;
    for (int t = 0; t < nthreads; t++) {
        Z += zpart[8 * t];
        zpart[8 * t] = 0;
    }
    return Z;
}

/* The data every loop body uses. */
graph_t W;
state_t S;
double *Y, *beta, *pc, *P, *Fattr, *Frep, *Fd, Zall;

/* Phase 1: P */

/* Fill p[] with p_{j|i} = (w_j / wmax)^beta / sum, return the entropy. */
double entropy(const double *w, int d, double wmax, double beta, double *p) {
    double sum = 0, H = 0;
    for (int k = 0; k < d; k++) {
        p[k] = pow(w[k] / wmax, beta);
        sum += p[k];
    }
    for (int k = 0; k < d; k++) {
        p[k] /= sum;
        if (p[k] > 0) {
            H -= p[k] * log(p[k]);
        }
    }
    return H;
}

/* One row: the p_{j|i} of node i, and its beta (0 if uniform). */
double row_probabilities(const double *w, int d, double u, double *p) {
    double wmax = w[0], wmin = w[0];
    for (int k = 1; k < d; k++) {
        if (w[k] > wmax) {
            wmax = w[k];
        }
        if (w[k] < wmin) {
            wmin = w[k];
        }
    }

    /* uniform row: few neighbors, or all weights equal */
    if (u >= d || wmin == wmax) {
        for (int k = 0; k < d; k++) {
            p[k] = 1.0 / d;
        }
        return 0;
    }

    double target = log(u);
    double lo = 0, hi = 1;

    /* find hi with H(hi) < target */
    while (entropy(w, d, wmax, hi, p) > target && hi < 1e6) {
        hi *= 2;
    }

    /* bisection: H decreases as beta grows */
    double beta = hi;
    for (int it = 0; it < 200; it++) {
        beta = (lo + hi) / 2;
        double H = entropy(w, d, wmax, beta, p);
        if (fabs(H - target) < 1e-5) {
            break;
        }
        if (H > target) {
            lo = beta;
        } else {
            hi = beta;
        }
    }
    return beta;
}

/* Index of entry (i in column j), i.e. where p_{i|j} is stored. */
long find(const graph_t *W, long j, long i) {
    long lo = W->colptr[j], hi = W->colptr[j + 1] - 1;   /* rows are sorted */
    while (lo < hi) {
        long mid = (lo + hi) / 2;
        if (W->row[mid] < i) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/* Phases 3-4: quadtree, Barnes-Hut */
int     L;                  /* depth */
double  box_x, box_y, side; /* bounding square: corner and side length */
long   *cnt;                /* number of points in each cell */
double *cmx, *cmy;          /* center of mass of each cell */
long   *start, *perm;       /* leaf c holds points perm[start[c] .. start[c+1]-1] */
double  t_sorted;           /* time when the points are sorted into leaves */
long   *leaf;               /* leaf of each point */
long    level;              /* the level being combined in build_tree */

long off(int l) {
    return ((1L << (2 * l)) - 1) / 3;
}

/* Morton code: interleave the bits of cx and cy. */
long morton(long cx, long cy) {
    long m = 0;
    for (int b = 0; b < L; b++) {
        m |= ((cx >> b) & 1) << (2 * b);
        m |= ((cy >> b) & 1) << (2 * b + 1);
    }
    return m;
}

/* Loop bodies of build_tree. */
void body_clear(long c, int tid) {
    start[c] = 0;
}

void body_histogram(long i, int tid) {
    long k = 1L << L;
    long cx = (long)((Y[2*i]   - box_x) / side * k);
    long cy = (long)((Y[2*i+1] - box_y) / side * k);
    if (cx >= k) {
        cx = k - 1;
    }
    if (cy >= k) {
        cy = k - 1;
    }
    leaf[i] = morton(cx, cy);
    __atomic_fetch_add(&start[leaf[i] + 1], 1, __ATOMIC_RELAXED);   /* many threads, same counter */
}

void body_leaf_mass(long c, int tid) {
    long id = off(L) + c;
    double sx = 0, sy = 0;
    for (long p = start[c]; p < start[c + 1]; p++) {
        sx += Y[2*perm[p]];
        sy += Y[2*perm[p]+1];
    }
    cnt[id] = start[c + 1] - start[c];
    cmx[id] = cnt[id] ? sx / cnt[id] : 0;
    cmy[id] = cnt[id] ? sy / cnt[id] : 0;
}

void body_combine(long c, int tid) {
    long id = off(level) + c, ch = off(level + 1) + 4 * c, N = 0;
    double sx = 0, sy = 0;
    for (int q = 0; q < 4; q++) {
        N  += cnt[ch + q];
        sx += cnt[ch + q] * cmx[ch + q];
        sy += cnt[ch + q] * cmy[ch + q];
    }
    cnt[id] = N;
    cmx[id] = N ? sx / N : 0;
    cmy[id] = N ? sy / N : 0;
}

void build_tree(long n) {
    /* bounding square (sequential: one pass, about a millisecond) */
    double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
    for (long i = 0; i < n; i++) {
        xmin = fmin(xmin, Y[2*i]);
        xmax = fmax(xmax, Y[2*i]);
        ymin = fmin(ymin, Y[2*i+1]);
        ymax = fmax(ymax, Y[2*i+1]);
    }
    box_x = xmin;
    box_y = ymin;
    side = fmax(xmax - xmin, ymax - ymin) * 1.0001;

    /* leaf of every point, then counting sort of the points by leaf */
    long nleaves = 1L << (2 * L);
    leaf = malloc(n * sizeof(long));
    parallel_for(nleaves + 1, 4096, body_clear);
    parallel_for(n, 4096, body_histogram);

    /* prefix sum and scatter stay sequential: O(4^L + n), a few ms */
    for (long c = 0; c < nleaves; c++) {                /* prefix sum */
        start[c + 1] += start[c];
    }
    long *pos = malloc(nleaves * sizeof(long));
    for (long c = 0; c < nleaves; c++) {
        pos[c] = start[c];
    }
    for (long i = 0; i < n; i++) {                      /* scatter */
        perm[pos[leaf[i]]++] = i;
    }
    free(pos);
    free(leaf);

    t_sorted = now();

    /* leaves, then upper levels bottom-up */
    parallel_for(nleaves, 256, body_leaf_mass);
    for (level = L - 1; level >= 0; level--) {
        parallel_for(1L << (2 * level), 1024, body_combine);
    }
}

/* Barnes-Hut walk for point i, starting at cell c of level l.
 * Adds to *z the sum of (1+d^2)^-1 and to (*fx,*fy) the sum of (1+d^2)^-2 (y_i - y_j). */
void walk(const double *Y, long i, int l, long c, double theta,
          double *z, double *fx, double *fy) {
    long id = off(l) + c;
    if (cnt[id] == 0) {
        return;
    }
    double dx = Y[2*i] - cmx[id], dy = Y[2*i+1] - cmy[id];
    double d2 = dx*dx + dy*dy;
    double diag = side / (1L << l) * sqrt(2.0);

    if (diag * diag < theta * theta * d2) {
        /* far enough: the whole cell acts as one point */
        double q = 1 / (1 + d2);
        *z  += cnt[id] * q;
        *fx += cnt[id] * q * q * dx;
        *fy += cnt[id] * q * q * dy;
    } else if (l == L) {
        /* leaf: every point exactly */
        for (long p = start[c]; p < start[c + 1]; p++) {
            long j = perm[p];
            if (j == i) {
                continue;                       /* no self-interaction */
            }
            double ex = Y[2*i] - Y[2*j], ey = Y[2*i+1] - Y[2*j+1];
            double q = 1 / (1 + ex*ex + ey*ey);
            *z  += q;
            *fx += q * q * ex;
            *fy += q * q * ey;
        }
    } else {
        /* too close: open the cell */
        for (int q = 0; q < 4; q++) {
            walk(Y, i, l + 1, 4 * c + q, theta, z, fx, fy);
        }
    }
}

/* Exact O(n^2) repulsion, for comparison on small graphs. */
void body_direct(long i, int tid) {
    double z = 0, fx = 0, fy = 0;
    for (long j = 0; j < W.n; j++) {
        if (j == i) {
            continue;
        }
        double dx = Y[2*i] - Y[2*j], dy = Y[2*i+1] - Y[2*j+1];
        double q = 1 / (1 + dx*dx + dy*dy);
        z  += q;
        fx += q * q * dx;
        fy += q * q * dy;
    }
    zpart[8 * tid] += z;
    Fd[2*i] = fx;
    Fd[2*i+1] = fy;
}

/* max |x - xref| / max |xref| */
double relerr(const double *x, const double *xref, long len) {
    double e = 0, m = 0;
    for (long k = 0; k < len; k++) {
        e = fmax(e, fabs(x[k] - xref[k]));
        m = fmax(m, fabs(xref[k]));
    }
    return e / m;
}

/* ======================= Phase loop bodies ======================= */

/* Phase 1a: the p_{j|i} and beta of node i. */
void body_row(long i, int tid) {
    long a = W.colptr[i], d = W.colptr[i + 1] - a;
    beta[i] = row_probabilities(W.val + a, d, S.u, pc + a);
}

/* Phase 1b: symmetrize the row of node i. */
void body_symmetrize(long i, int tid) {
    for (long k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        long j = W.row[k];
        P[k] = (pc[k] + pc[find(&W, j, i)]) / (2.0 * W.n);
    }
}

/* Phase 2: attraction on node i. */
void body_attraction(long i, int tid) {
    double fx = 0, fy = 0;
    for (long k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
        long j = W.row[k];
        double dx = Y[2*i] - Y[2*j], dy = Y[2*i+1] - Y[2*j+1];
        double a = P[k] / (1 + dx*dx + dy*dy);
        fx += a * dx;
        fy += a * dy;
    }
    Fattr[2*i] = fx;
    Fattr[2*i+1] = fy;
}

/* Phase 4: Barnes-Hut walk for point i. */
void body_walk(long i, int tid) {
    double z = 0, fx = 0, fy = 0;
    walk(Y, i, 0, 0, S.theta, &z, &fx, &fy);
    zpart[8 * tid] += z;
    Frep[2*i] = fx;
    Frep[2*i+1] = fy;
}

/* Divide a force by Z (Zall is set before the loop). */
void body_divide_rep(long k, int tid) {
    Frep[k] /= Zall;
}

void body_divide_direct(long k, int tid) {
    Fd[k] /= Zall;
}

/* main */

int main(int argc, char **argv) {
    ref_t R;
    if (argc < 2 || read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) {
        return 1;
    }
    L = argc > 2 ? atoi(argv[2]) : 8;
    if (getenv("NTHREADS")) {
        nthreads = atoi(getenv("NTHREADS"));
    }
    if (nthreads < 1 || nthreads > MAXT) {
        fprintf(stderr, "NTHREADS must be 1..%d\n", MAXT);
        return 1;
    }

    long n = W.n, nnz = W.nnz;
    Y     = S.Y0;
    beta  = malloc(n * sizeof(double));
    pc    = malloc(nnz * sizeof(double));   /* p_{j|i} */
    P     = malloc(nnz * sizeof(double));   /* p_ij    */
    Fattr = malloc(2 * n * sizeof(double));
    Frep  = malloc(2 * n * sizeof(double));

    long ncells = off(L + 1);
    cnt   = malloc(ncells * sizeof(long));
    cmx   = malloc(ncells * sizeof(double));
    cmy   = malloc(ncells * sizeof(double));
    start = malloc(((1L << (2 * L)) + 1) * sizeof(long));
    perm  = malloc(n * sizeof(long));

    /* ---- Phase 1: P ---- */
    double t0 = now();
    parallel_for(n, 64, body_row);
    parallel_for(n, 256, body_symmetrize);

    /* ---- Phase 2: attraction ---- */
    double t1 = now();
    parallel_for(n, 256, body_attraction);

    /* ---- Phase 3: build the quadtree ---- */
    double t2 = now();
    build_tree(n);

    /* ---- Phase 4: Barnes-Hut walk for every point ---- */
    double t3 = now();
    parallel_for(n, 64, body_walk);
    double Z = sum_zpart();
    Zall = Z;
    parallel_for(2 * n, 4096, body_divide_rep);
    double t4 = now();

    /* ---- Check against the reference ---- */
    double eb = 0;
    for (long i = 0; i < n; i++) {
        eb = fmax(eb, fabs(beta[i] - R.beta[i]));
    }
    printf("%s: n = %ld, nnz = %ld, L = %d, threads = %d\n", argv[1], n, nnz, L, nthreads);
    printf("  time  P %.4f s, attraction %.4f s, tree %.4f s, mass %.4f s, walk %.4f s\n",
           t1 - t0, t2 - t1, t_sorted - t2, t3 - t_sorted, t4 - t3);
    printf("  error beta %.2e, Fattr %.2e, Frep %.2e, Z %.2e\n", eb,
           relerr(Fattr, R.Fattr, 2 * n), relerr(Frep, R.Frep, 2 * n), fabs(Z - R.Z) / R.Z);

    /* ---- Exact repulsion, only for small graphs ---- */
    if (n <= 50000) {
        Fd = malloc(2 * n * sizeof(double));
        double t5 = now();
        parallel_for(n, 64, body_direct);
        double Zd = sum_zpart();
        Zall = Zd;
        parallel_for(2 * n, 4096, body_divide_direct);
        double t6 = now();
        printf("  direct O(n^2): %.4f s, error Frep %.2e, Z %.2e\n", t6 - t5,
               relerr(Fd, R.Frep, 2 * n), fabs(Zd - R.Z) / R.Z);
    }
    printf("\n");
    return 0;
}