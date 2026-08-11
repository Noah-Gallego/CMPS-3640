#include <stdio.h>
#include <omp.h>
static long num_steps = 100000000;
double step;

#define RUNS 3

double run_pi(double *time_out)
{
    long i;
    double pi, sum = 0.0;
    double start_time = omp_get_wtime();

    #pragma omp parallel for reduction(+:sum) schedule(runtime)
    for (i = 1; i <= num_steps; i++) {
        double x = (i - 0.5) * step;
        sum = sum + 4.0 / (1.0 + x * x);
    }

    pi = step * sum;
    *time_out = omp_get_wtime() - start_time;
    return pi;
}

int main()
{
    const char *names[5] = {"runtime (OMP_SCHEDULE)", "static", "dynamic",
                            "guided", "auto"};
    omp_sched_t kinds[5] = {(omp_sched_t)0, omp_sched_static,
                            omp_sched_dynamic, omp_sched_guided,
                            omp_sched_auto};
    int c, r;

    step = 1.0 / (double) num_steps;

    for (c = 0; c < 5; c++) {
        if (c > 0)
            omp_set_schedule(kinds[c], 0);   /* 0 = default chunk size */

        double best = 1e30, pi = 0.0;
        for (r = 0; r < RUNS; r++) {         /* best of 3 */
            double t;
            pi = run_pi(&t);
            if (t < best) best = t;
        }
        printf("%-24s pi=%lf time=%lf seconds\n", names[c], pi, best);
    }
    return 0;
}
