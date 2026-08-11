#include <stdio.h>
#include <omp.h>

static long num_steps = 100000000;
double step;

int main(void)
{
    double pi, sum = 0.0;
    double start_time, run_time;

    step = 1.0 / (double)num_steps;   /* shared setup done before the region */

    start_time = omp_get_wtime();

    #pragma omp parallel shared(sum)
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        long i;
        double x, local = 0.0;

        #pragma omp single nowait
        {   /* executed by one (any) thread; nowait: no implicit barrier */
            printf("computing pi with %d threads\n", nthreads);
        }

        for (i = id; i < num_steps; i += nthreads) {  /* SPMD striding */
            x = (i + 0.5) * step;
            local += 4.0 / (1.0 + x * x);
        }

        #pragma omp atomic
        sum += local;
    }

    pi = step * sum;
    run_time = omp_get_wtime() - start_time;
    printf("\n pi with %ld steps is %lf in %lf seconds\n ",
           num_steps, pi, run_time);
    return 0;
}
