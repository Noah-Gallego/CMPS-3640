#include <stdio.h>
#include <omp.h>
static long num_steps = 100000000;
double step;
int main ()
{
	  int i;
	  double x, pi, sum = 0.0;
	  double start_time, run_time;

	  step = 1.0/(double) num_steps; // width of each rectangle: split [0,1] into num_steps equal slices

        	 
	  start_time = omp_get_wtime();// this is the timer we want to use when using OpemMP

	  for (i=1;i<= num_steps; i++){
		  x = (i-0.5)*step;              // midpoint (x value) of the i-th rectangle
		  sum = sum + 4.0/(1.0+x*x);     // add the height 4/(1+x^2) at that midpoint to the running sum
	  }

	  pi = step * sum; // area = width * sum of heights; this approximates the integral, i.e. pi
	  run_time = omp_get_wtime() - start_time;
	  printf("\n pi with %ld steps is %lf in %lf seconds\n ",num_steps,pi,run_time);
}	  





