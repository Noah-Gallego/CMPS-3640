#include <stdio.h>
#include <omp.h>
#include <stdlib.h>

#define MAX_THREADS 32

static long num_steps = 100000000;
double step;

int main (int argc, char *argv[])
{
	  double pi = 0.0;
	  double sum[MAX_THREADS];        /* shared: one partial sum per thread, survives the join */
	  int nthreads;                   /* shared: actual number of threads we received */
	  int requested = 4;              /* number of threads to request (override on command line) */
	  double start_time, run_time;

	  step = 1.0/(double) num_steps;

	  if (argc > 1) requested = atoi(argv[1]);
	  if (requested > MAX_THREADS) requested = MAX_THREADS; /* keep sum[] in bounds */

	  omp_set_num_threads(requested); /* REQUEST threads; we may receive fewer */

	  start_time = omp_get_wtime();

	  #pragma omp parallel            /* FORK: team of threads, all run this block */
	  {
		  int i;
		  int id = omp_get_thread_num();       /* this thread's ID (0..nthrds-1), local */
		  int nthrds = omp_get_num_threads();  /* threads actually in the team, local */
		  double x;                            /* local x so threads don't overwrite each other */
		  double partial = 0.0;                /* local running sum for this thread */

		  if (id == 0) nthreads = nthrds;      /* master records the ACTUAL team size */

		  /* cyclic distribution: thread id takes iterations id+1, id+1+nthrds, ...
		     so no two threads compute the same rectangle */
		  for (i = id+1; i <= num_steps; i += nthrds){
			  x = (i-0.5)*step;
			  partial = partial + 4.0/(1.0+x*x);
		  }
		  sum[id] = partial;                   /* copy into shared array BEFORE the join,
		                                          because local variables die at the join */
	  }                               /* JOIN: locals (i, id, nthrds, x) are destroyed here */

	  {
		  int t;
		  for (t = 0; t < nthreads; t++)       /* master combines the surviving partial sums */
			  pi += sum[t];
		  pi = step * pi;
	  }

	  run_time = omp_get_wtime() - start_time;
	  printf("\n pi with %ld steps is %lf in %lf seconds using %d of %d requested threads\n ",
			  num_steps, pi, run_time, nthreads, requested);
}
