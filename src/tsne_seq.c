#include "data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

double entropy(const double *w, int d, double wmax, double beta, double *p){
    double sum = 0,  H = 0;
    for (int i = 0; i < d; i++){
        p[i] = pow(w[i] / wmax, beta); sum += p[i];
    }
    for (int i = 0; i < d; i++){
        p[i] /= sum;
        if(p[i] > 0){
            H -= p[i] * log(p[i]);
        }
    }
    return H; 
}
double row_probabilities(const double *w, int d, double u, double *p){
    double wmax = w[0], wmin = w[0];
    for (int k = 1; k<d; k++){
        if (w[k]>wmax){
            wmax = w[k];
        }
        if (w[k] < wmax){
            wmin = w[k];
        }
    }
    if (u >=d || wmin == wmax){
        for (int k = 0; k < d; k++){
            p[k] = 1.0 / d;
        }
        return 0;
    }
    double target = log(u);
    double lo = 0, hi = 1;

    while (entropy(w, d, wmax, hi, p) > target && hi < 1e6){
        hi *= 2;
    }

    double beta = hi;

    for (int it = 0; it < 200; it++) {
        beta = (lo + hi) / 2;
        double H = entropy(w, d, wmax, beta, p);

        if (fabs(H - target) < 1e-5) break;

        if (H > target){
        lo = beta;
        }else hi = beta;
    }
    return beta;
}

long find(const graph_t *W, long j, long i){
    long lo = W -> colptr[j], hi = W -> colptr[j+1] - 1;
    while (lo < hi){
        long mid = (lo + hi) / 2;
        if (W -> row[mid] < i) lo =mid + 1; else hi = mid;
    }
    return lo;
}

int main(int argc, char **argv){
    graph_t W; state_t S; ref_t R;

    if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R))
    return 1;
    
    long n = W.n, nnz = W.nnz;
    double *Y = S.Y0;
    double *beta = malloc(n * sizeof(double));
    double * pc = malloc(nnz * sizeof(double)); /* p_{j|i} */
    double *P = malloc(nnz * sizeof(double)); /* p_ij */
    double * Fattr = malloc(2 * n * sizeof(double));

    double t0 = now();
    for (long i = 0; i < n; i++) {
        long a = W.colptr[i], d = W.colptr[i + 1] - a;
        beta[i] = row_probabilities(W.val + a, d, S.u, pc + a);
    }

    for (long i = 0; i < n; i++){
        for (long k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
            long j = W.row[k];
            P[k] = (pc[k] + pc[find(&W, j, i)]) / (2.0 * n);
        }
    }

    double t1 = now();
    for (long i = 0; i < n; i++) {
        double fx = 0, fy = 0;
        for (long k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
            long j = W.row[k];
            double dx = Y[2*i] - Y[2*j], dy = Y[2*i+1] - Y[2*j+1];
            double a = P[k] / (1 + dx*dx + dy*dy);
            fx += a * dx; fy += a * dy;
        }
        Fattr[2*i] = fx; Fattr[2*i+1] = fy;
    }
    double t2 = now();

    /* ---- Check against the reference ---- */
    double eb = 0, ef = 0, fref = 0;
    for (long i = 0; i < n; i++) eb = fmax(eb, fabs(beta[i] - R.beta[i]));
    for (long k = 0; k < 2 * n; k++) {
        ef = fmax(ef, fabs(Fattr[k] - R.Fattr[k]));
        fref = fmax(fref, fabs(R.Fattr[k]));
    }
    printf("%s: n = %ld, nnz = %ld\n", argv[1], n, nnz);
    printf("  time  P %.4f s, attraction %.4f s\n", t1 - t0, t2 - t1);
    printf("  error beta %.2e, Fattr %.2e\n\n", eb, ef / fref);
    return 0;
    
}
