/* Tabular LoRA Adapter Projection & Calibration Engine — C11 Reference Implementation (pytorch-lora-tabular-ml-kit) */
#include <math.h>
#include <stddef.h>

double sigmoid_temp(double x, double temp) {
    if (temp < 1e-6) temp = 1e-6;
    return 1.0 / (1.0 + exp(-x / temp));
}

double quantize_int8_mae(const double *values, size_t n) {
    if (n == 0) return 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs(values[i]);
        if (a > max_abs) max_abs = a;
    }
    double scale = max_abs == 0.0 ? 1.0 : max_abs / 127.0;
    double mae = 0.0;
    for (size_t i = 0; i < n; i++) {
        double q = round(values[i] / scale);
        if (q > 127.0) q = 127.0;
        if (q < -127.0) q = -127.0;
        mae += fabs(values[i] - q * scale);
    }
    return mae / (double)n;
}

double lora_scalar_delta(double x0, double x1, double b0, double b1, double alpha, int rank) {
    if (rank < 1) rank = 1;
    return (b0 * x0 + b1 * x1) * (alpha / (double)rank);
}
