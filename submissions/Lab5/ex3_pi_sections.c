#include <stdio.h>
#include <omp.h>

static long num_steps = 100000000;
double step;

static double partial(long lo, long hi)
{
    long i;
    double x, s = 0.0;
    for (i = lo; i < hi; i++) {
        x = (i + 0.5) * step;
        s += 4.0 / (1.0 + x * x);
    }
    return s;
}

int main(void)
{
    double pi, s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double start_time, run_time;
    long q = num_steps / 4;

    step = 1.0 / (double)num_steps;

    start_time = omp_get_wtime();

    #pragma omp parallel sections shared(s0, s1, s2, s3)
    {
        #pragma omp section
        s0 = partial(0 * q, 1 * q);      /* [0.00, 0.25) */
        #pragma omp section
        s1 = partial(1 * q, 2 * q);      /* [0.25, 0.50) */
        #pragma omp section
        s2 = partial(2 * q, 3 * q);      /* [0.50, 0.75) */
        #pragma omp section
        s3 = partial(3 * q, num_steps);  /* [0.75, 1.00) */
    } /* implicit barrier at end of sections/parallel region */

    pi = step * (s0 + s1 + s2 + s3);
    run_time = omp_get_wtime() - start_time;
    printf("\n pi with %ld steps is %lf in %lf seconds\n ",
           num_steps, pi, run_time);
    return 0;
}
