#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N      100000000L      /* 1e8 elements                */
#define CHUNK  1000000L        /* iterations per chunk (100)  */
#define NCHUNKS (N / CHUNK)

int main(void)
{
    double *a = malloc(N * sizeof(double));
    double sum = 0.0;
    long done = 0;             /* shared progress counter */
    long c, i;
    double start, run_time;

    for (i = 0; i < N; i++)    /* expected average = 49.5 */
        a[i] = (double)(i % 100);

    start = omp_get_wtime();

    #pragma omp parallel shared(a, sum, done) private(c, i)
    {
        #pragma omp master
        if (omp_get_num_threads() > 1) {  /* solo run: skip polling, go straight to the loop */
            long seen, last_pct = -10;
            do {
                #pragma omp atomic read
                seen = done;
                long pct = 100 * seen / N;
                if (pct >= last_pct + 10) {   /* print every 10% */
                    printf("progress: %3ld%% (%ld of %ld iterations)\n",
                           pct, seen, N);
                    fflush(stdout);
                    last_pct = pct;
                }
            } while (seen < N);
        } /* master: no implicit barrier, workers never waited here */

        #pragma omp for nowait schedule(dynamic)
        for (c = 0; c < NCHUNKS; c++) {
            double local = 0.0;
            for (i = c * CHUNK; i < (c + 1) * CHUNK; i++)
                local += a[i];
            #pragma omp atomic
            sum += local;
            #pragma omp atomic
            done += CHUNK;     /* one update per chunk, not per element */
        }
    } /* implicit barrier at end of parallel region */

    run_time = omp_get_wtime() - start;
    printf("average of %ld elements is %lf in %lf seconds (%d threads)\n",
           N, sum / (double)N, run_time, omp_get_max_threads());
    free(a);
    return 0;
}
