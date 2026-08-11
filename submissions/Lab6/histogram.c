#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N 100000
#define BINS 10
#define TRIALS 3

int main(void)
{
    static int a[N];
    long serial_hist[BINS], parallel_hist[BINS];
    double t, serial_best = 1e30, parallel_best = 1e30;
    int i, b;

    /* Part 1: array of 100,000 ints, random values 0-9 (fixed seed) */
    srand(3640);
    for (i = 0; i < N; i++)
        a[i] = rand() % 10;

    /* Part 2: serial histogram, best of 3 timings */
    for (int trial = 0; trial < TRIALS; trial++) {
        for (b = 0; b < BINS; b++)
            serial_hist[b] = 0;
        t = omp_get_wtime();
        for (i = 0; i < N; i++)
            serial_hist[a[i]]++;
        t = omp_get_wtime() - t;
        if (t < serial_best)
            serial_best = t;
    }

    /* Part 3: parallel histogram with one lock per bin, best of 3 timings */
    omp_lock_t hist_locks[BINS];
    for (b = 0; b < BINS; b++)
        omp_init_lock(&hist_locks[b]);

    for (int trial = 0; trial < TRIALS; trial++) {
        for (b = 0; b < BINS; b++)
            parallel_hist[b] = 0;
        t = omp_get_wtime();
        #pragma omp parallel for
        for (i = 0; i < N; i++) {
            int v = a[i];
            omp_set_lock(&hist_locks[v]);
            parallel_hist[v]++;
            omp_unset_lock(&hist_locks[v]);
        }
        t = omp_get_wtime() - t;
        if (t < parallel_best)
            parallel_best = t;
    }

    for (b = 0; b < BINS; b++)
        omp_destroy_lock(&hist_locks[b]);

    printf("Threads used: %d\n", omp_get_max_threads());
    printf("Bin  Serial  Parallel\n");
    int match = 1;
    for (b = 0; b < BINS; b++) {
        printf("%3d  %6ld  %8ld\n", b, serial_hist[b], parallel_hist[b]);
        if (serial_hist[b] != parallel_hist[b])
            match = 0;
    }
    printf("Histograms match: %s\n", match ? "YES" : "NO");
    printf("Serial time (best of %d):   %f s\n", TRIALS, serial_best);
    printf("Parallel time (best of %d): %f s\n", TRIALS, parallel_best);
    printf("Speedup: %.3f\n", serial_best / parallel_best);

    return 0;
}
