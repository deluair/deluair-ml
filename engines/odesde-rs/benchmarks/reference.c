#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void scalar(void) {
    const double h = 1.0 / 8192, gamma = 1.0 - sqrt(0.5);
    const double rate = -1000.0, z = rate * h, d = 1.0 - gamma * z;
    const double right = 0.5 * h / d, left = right * (1.0 + (1.0 - 2.0 * gamma) * z / d);
    const double retain = 1.0 + rate * (left + right);
    double *forcing = calloc(131073, sizeof *forcing);
    if (!forcing) exit(EXIT_FAILURE);
    for (int i = 0; i <= 131072; ++i) {
        forcing[i] = 1000.0 * cos(i * h) - sin(i * h);
    }
    volatile double initial = 1.0;
    for (int run = -1; run < 9; ++run) {
        const double start = now();
        double y = initial, checksum = 0.0;
        for (int i = 0; i < 131072; ++i) {
            y = retain * y + (left * forcing[i] + right * forcing[i + 1]);
            checksum += y;
        }
        const double elapsed = now() - start;
        printf("%.17g %.17g %.17g\n", elapsed, y, checksum);
    }
    free(forcing);
}

static void heat(void) {
    const double h = 1.0 / 32768, gamma = 1.0 - sqrt(0.5);
    double factors[128], state[128];
    for (int k = 1; k <= 128; ++k) {
        const double r = -(k * k), inverse = 1.0 / (1.0 - h * gamma * r);
        const double k1 = h * r * inverse;
        const double k2 = (h * (r * (1.0 + k1)) - 2.0 * h * gamma * r * k1) * inverse;
        factors[k - 1] = 1.0 + 0.5 * (k1 + k2);
    }
    for (int run = -1; run < 9; ++run) {
        for (int k = 1; k <= 128; ++k) state[k - 1] = 1.0 / (k * k);
        const double start = now();
        double checksum = 0.0;
        for (int i = 0; i < 1024; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 128; ++j) state[j] *= factors[j];
            for (int j = 0; j < 128; ++j) sum += state[j];
            checksum += sum;
        }
        printf("%.17g %.17g %.17g\n", now() - start, state[0], checksum);
    }
}

// Input is the same series-major array of squared returns as the Rust panel.
// Binary transfer, factor setup and output formatting are outside the timer.
static void panel(size_t width, size_t steps) {
    double *signals = calloc(width * steps, sizeof(double));
    double (*out)[16] = calloc(width, sizeof *out);
    if (!signals || !out || fread(signals, sizeof(double), width * steps, stdin) != width * steps)
        exit(EXIT_FAILURE);
    double gain[8], retain[8];
    const double gamma = 1.0 - sqrt(0.5);
    for (int j = 0; j < 8; ++j) {
        const double z = 1.0 / (1 << j), q = z / (1.0 + gamma * z);
        gain[j] = q * (1.0 - (0.5 - gamma) * q);
        retain[j] = 1.0 - gain[j];
    }
    for (int run = -1; run < 9; ++run) {
        const double start = now();
        for (size_t i = 0; i < width; ++i) {
            double x[8] = {0}, sums[8] = {0};
            for (size_t t = 0; t < steps; ++t) {
                const double u = signals[i * steps + t];
                for (int j = 0; j < 8; ++j) {
                    x[j] = fma(retain[j], x[j], gain[j] * u);
                    sums[j] += x[j];
                }
            }
            for (int j = 0; j < 8; ++j) {
                if (!isfinite(x[j]) || !isfinite(sums[j])) exit(EXIT_FAILURE);
                out[i][j] = x[j];
                out[i][8 + j] = sums[j];
            }
        }
        printf("%.17g", now() - start);
        for (size_t i = 0; i < width; ++i)
            for (int j = 0; j < 16; ++j) printf(" %.17g", out[i][j]);
        putchar('\n');
    }
    free(out);
    free(signals);
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_FAILURE;
    size_t width = strtoul(argv[1], NULL, 10), steps = strtoul(argv[2], NULL, 10);
    if (!steps || !width || width > SIZE_MAX / steps) return EXIT_FAILURE;
    scalar();
    heat();
    panel(width, steps);
    return 0;
}
