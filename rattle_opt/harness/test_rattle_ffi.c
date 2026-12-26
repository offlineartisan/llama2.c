#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/llama2c_rattle.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* Unmodified upstream run.c:matmul */
__attribute__((noinline))
static void matmul_shipped(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

/* Native C backport: 8-row tiled matmul */
__attribute__((noinline))
static void matmul_native_opt(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    int i;
    int first = 0;
#if !defined(__FAST_MATH__) && !defined(_OPENMP)
    first = d - d % 8;
    for (i = 0; i < first; i += 8) {
        // Share each input load across eight independent row sums.
        float sums[8] = {0};
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < 8; k++) {
                sums[k] += w[(size_t)(i + k) * n + j] * x[j];
            }
        }
        for (int k = 0; k < 8; k++) {
            xout[i + k] = sums[k];
        }
    }
#endif
    #pragma omp parallel for private(i)
    for (i = first; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

static int check_bit_exact(const char* label, const float* a, const float* b, int d) {
    for (int i = 0; i < d; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            fprintf(stderr, "MISMATCH %s at i=%d: 0x%08x (%g) vs 0x%08x (%g)\n",
                    label, i, ua, (double)a[i], ub, (double)b[i]);
            return 1;
        }
    }
    return 0;
}

static int verify_shape(int n, int d, uint32_t seed) {
    size_t wlen = (size_t)n * (size_t)d;
    float* w = (float*)malloc((wlen ? wlen : 1) * sizeof(float));
    float* x = (float*)malloc((n ? (size_t)n : 1) * sizeof(float));
    float* o_ship = (float*)malloc((d ? (size_t)d : 1) * sizeof(float));
    float* o_nat = (float*)malloc((d ? (size_t)d : 1) * sizeof(float));
    float* o_rbase = (float*)malloc((d ? (size_t)d : 1) * sizeof(float));
    float* o_ropt = (float*)malloc((d ? (size_t)d : 1) * sizeof(float));

    uint32_t s = seed;
    for (size_t k = 0; k < wlen; k++) {
        s = s * 1664525u + 1013904223u;
        w[k] = (float)((int32_t)s) * 1e-10f;
    }
    for (int k = 0; k < n; k++) {
        s = s * 1664525u + 1013904223u;
        x[k] = (float)((int32_t)s) * 1e-10f;
    }

    matmul_shipped(o_ship, x, w, n, d);
    matmul_native_opt(o_nat, x, w, n, d);
    llama2c_rattle_matmul_base(o_rbase, (size_t)d, x, (size_t)n, w, wlen, (size_t)n, (size_t)d);
    llama2c_rattle_matmul_opt(o_ropt, (size_t)d, x, (size_t)n, w, wlen, (size_t)n, (size_t)d);

    int err = 0;
    err |= check_bit_exact("shipped vs native_opt", o_ship, o_nat, d);
    err |= check_bit_exact("shipped vs rattle_base", o_ship, o_rbase, d);
    err |= check_bit_exact("shipped vs rattle_opt", o_ship, o_ropt, d);

    free(w); free(x); free(o_ship); free(o_nat); free(o_rbase); free(o_ropt);
    return err;
}

static void bench_shape(int n, int d, int iters) {
    size_t wlen = (size_t)n * (size_t)d;
    float* w = (float*)malloc(wlen * sizeof(float));
    float* x = (float*)malloc((size_t)n * sizeof(float));
    float* o = (float*)malloc((size_t)d * sizeof(float));
    uint32_t s = 0x12345678u;
    for (size_t k = 0; k < wlen; k++) { s = s * 1664525u + 1013904223u; w[k] = (float)((int32_t)s) * 1e-10f; }
    for (int k = 0; k < n; k++) { s = s * 1664525u + 1013904223u; x[k] = (float)((int32_t)s) * 1e-10f; }

    matmul_shipped(o, x, w, n, d);
    double t0 = now_ns();
    for (int it = 0; it < iters; it++) matmul_shipped(o, x, w, n, d);
    double dt_ship = (now_ns() - t0) / iters;

    t0 = now_ns();
    for (int it = 0; it < iters; it++) matmul_native_opt(o, x, w, n, d);
    double dt_nat = (now_ns() - t0) / iters;

    t0 = now_ns();
    for (int it = 0; it < iters; it++) llama2c_rattle_matmul_base(o, (size_t)d, x, (size_t)n, w, wlen, (size_t)n, (size_t)d);
    double dt_rb = (now_ns() - t0) / iters;

    t0 = now_ns();
    for (int it = 0; it < iters; it++) llama2c_rattle_matmul_opt(o, (size_t)d, x, (size_t)n, w, wlen, (size_t)n, (size_t)d);
    double dt_ro = (now_ns() - t0) / iters;

    printf("(%5d x %4d): shipped=%7.1fus native_opt=%7.1fus (%.2fx) rattle_base=%7.1fus rattle_opt=%7.1fus (%.2fx)\n",
           d, n, dt_ship/1e3, dt_nat/1e3, dt_ship/dt_nat, dt_rb/1e3, dt_ro/1e3, dt_ship/dt_ro);
    free(w); free(x); free(o);
}

int main(void) {
    const int shapes[][2] = {
        {0, 0}, {0, 7}, {5, 0}, {1, 1}, {7, 3}, {8, 8}, {13, 15},
        {64, 64}, {64, 172}, {64, 512}, {288, 288}, {288, 768}, {768, 288}
    };
    int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    for (int i = 0; i < nshapes; i++) {
        if (verify_shape(shapes[i][0], shapes[i][1], 1000u + (uint32_t)i) != 0) {
            return 1;
        }
    }
    printf("PARITY_OK: 0 ULP bit-exact across %d shapes (shipped == native_opt == rattle_base == rattle_opt)\n", nshapes);
    bench_shape(64, 64, 20000);
    bench_shape(288, 288, 2000);
    bench_shape(288, 768, 1000);
    bench_shape(768, 768, 300);
    bench_shape(768, 2048, 100);
    return 0;
}
