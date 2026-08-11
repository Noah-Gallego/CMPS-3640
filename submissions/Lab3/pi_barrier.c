#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define MAX_THREADS 32

static long num_steps = 100000000;
double step;

int main(int argc, char **argv)
{
	int nthreads = (argc > 1) ? atoi(argv[1]) : 1;
	double partial[MAX_THREADS];
	double pi = 0.0;
	double start_time, run_time;

	step = 1.0 / (double) num_steps;
	omp_set_num_threads(nthreads);

	start_time = omp_get_wtime();

	#pragma omp parallel
	{
		int i, id, nthrds;
		double x, sum = 0.0;

		id = omp_get_thread_num();
		nthrds = omp_get_num_threads();

		for (i = id + 1; i <= num_steps; i += nthrds) {
			x = (i - 0.5) * step;
			sum = sum + 4.0 / (1.0 + x * x);
		}
		partial[id] = sum;

		#pragma omp barrier /* wait until every partial sum is written */

		if (id == 0) {
			for (i = 0; i < nthrds; i++)
				pi += partial[i];
			pi *= step;
		}
	}

	run_time = omp_get_wtime() - start_time;
	printf("barrier: pi with %ld steps is %lf in %lf seconds (%d threads)\n",
	       num_steps, pi, run_time, nthreads);
	return 0;
}
