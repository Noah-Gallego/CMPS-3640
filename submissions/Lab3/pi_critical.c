#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

static long num_steps = 100000000;
double step;

int main(int argc, char **argv)
{
	int nthreads = (argc > 1) ? atoi(argv[1]) : 1;
	double pi, full_sum = 0.0;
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

		#pragma omp critical /* one thread at a time updates full_sum */
		full_sum += sum;
	}

	pi = step * full_sum;
	run_time = omp_get_wtime() - start_time;
	printf("critical: pi with %ld steps is %lf in %lf seconds (%d threads)\n",
	       num_steps, pi, run_time, nthreads);
	return 0;
}
