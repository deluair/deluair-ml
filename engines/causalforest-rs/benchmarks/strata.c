// Same byte input, five independent histograms and score moments as Rust.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void fit(const uint8_t *cells, size_t n, double *out, int *groups) {
    size_t h[5][256] = {0}, totals[256] = {0};
    size_t span = (n / 40) * 5;
    for (size_t offset = 0; offset < span; offset += 5)
        for (int j = 0; j < 8; ++j)
            for (int f = 0; f < 5; ++f) h[f][cells[j*span+offset+f]]++;
    size_t i = span * 8;
    for (; i + 5 <= n; i += 5)
        for (int f = 0; f < 5; ++f) h[f][cells[i+f]]++;
    for (; i < n; ++i) h[i%5][cells[i]]++;
    for (int f = 0; f < 5; ++f)
        for (int j = 0; j < 256; ++j) totals[j] += h[f][j];
    int last = 255;
    while (last > 0 && !totals[last]) last--;
    *groups = last/4+1;
    double m[65][3] = {0};
    for (int g = 0; g < *groups; ++g) {
        int j = g*4;
        for (int f = 0; f < 5; ++f) {
            double a = totals[j]-h[f][j], b = totals[j+1]-h[f][j+1];
            double c = totals[j+2]-h[f][j+2], d = totals[j+3]-h[f][j+3];
            if (a+b == 0 || c+d == 0) exit(2);
            double e = (c+d)/(a+b+c+d), m0 = b/(a+b), m1 = d/(c+d);
            double diff = m1-m0;
            double scores[] = {diff+m0/(1-e), diff-(1-m0)/(1-e),
                               diff-m1/e, diff+(1-m1)/e};
            for (int k = 0; k < 4; ++k) {
                double count = h[f][j+k], s = scores[k];
                for (int r = 0; r <= g+1; r += g+1) {
                    m[r][0] += count;
                    m[r][1] += count*s;
                    m[r][2] += count*s*s;
                }
            }
        }
    }
    for (int g = 0; g <= *groups; ++g) {
        double count = m[g][0], avg = m[g][1]/count;
        out[2*g] = avg;
        out[2*g+1] = sqrt(fmax(0., m[g][2]/count-avg*avg)/(count-1));
    }
}

static double ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000. + t.tv_nsec*1e-6;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    FILE *fp = fopen(argv[1],"r");
    if (!fp) return 1;
    fseek(fp,0,SEEK_END);
    long len = ftell(fp);
    rewind(fp);
    uint8_t *cells = malloc(len);
    char line[64];
    if (!cells || !fgets(line,sizeof line,fp)) return 1;
    size_t n = 0;
    while (fgets(line,sizeof line,fp)) cells[n++] = (uint8_t)atoi(line);
    fclose(fp);
    double out[130];
    int groups, reps = atoi(argv[2]);
    double start = ms();
    for (int r = 0; r < reps; ++r) {
        fit(cells,n,out,&groups);
        __asm__ volatile("" : : "r"(out) : "memory");
    }
    printf("%.17g",(ms()-start)/reps);
    for (int i = 0; i < 2*(groups+1); ++i) printf(" %.17g",out[i]);
    puts("");
    free(cells);
}
