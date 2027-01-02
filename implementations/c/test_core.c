#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

double sigmoid_temp(double x, double temp);
double quantize_int8_mae(const double *values, size_t n);
double lora_scalar_delta(double x0, double x1, double b0, double b1, double alpha, int rank);

int main(void) {
    assert(fabs(sigmoid_temp(0.0, 1.0) - 0.5) < 1e-9);
    assert(sigmoid_temp(2.0, 1.0) > sigmoid_temp(2.0, 2.0));
    double vals[5] = {-1.0, -0.25, 0.0, 0.5, 1.0};
    assert(quantize_int8_mae(vals, 5) < 0.01);
    assert(fabs(lora_scalar_delta(1.0, 2.0, 2.0, 1.0, 4.0, 2) - 8.0) < 1e-9);
    printf("C11 test_core passed (4/4)\n");
    return 0;
}
