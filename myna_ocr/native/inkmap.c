/* ink_map (crop.py) and the page histogram (detect.page_bg) in C, bit-identical to the NumPy code (2026-11-25).
   ink_map_u8: 256-bin histogram, the strip's median / PAPER / INK percentiles exactly as crop._pct (searchsorted on the
   cumulative counts, linear interpolation in double), then the float32 table clip((paper - s) / (paper - ink), 0, 1)
   with paper and (paper - ink) rounded to float32 first (NumPy 2 scalar rules), applied to every pixel.
   Build: gcc -O2 -fPIC -shared -ffp-contract=off inkmap.c -o libinkmap.so */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

static int search_right(const int64_t *cum, double v) {   /* np.searchsorted(cum, v, side="right") on 256 bins */
    int k = 0;
    while (k < 256 && (double)cum[k] <= v) k++;
    return k;
}

static double pct(const int64_t *cum, long n, double q) {
    double pos = ((double)(n - 1) * q) / 100.0;
    double lo = floor(pos);
    long lo_i = (long)lo;
    long hi_i = lo_i + 1 < n - 1 ? lo_i + 1 : n - 1;
    int vlo = search_right(cum, (double)lo_i), vhi = search_right(cum, (double)hi_i);
    return (double)vlo + (double)(vhi - vlo) * (pos - (double)lo_i);
}

void hist_u8(const uint8_t *a, long n, int64_t *h) {   /* 8 interleaved tables (runs of one value), the same counts */
    uint32_t h8[8][256]; long i = 0;
    for (int q = 0; q < 8; q++) for (int k = 0; k < 256; k++) h8[q][k] = 0;
    for (int k = 0; k < 256; k++) h[k] = 0;
    while (i < n) {
        long e = n - i > (1L << 28) ? i + (1L << 28) : n;   /* flush before uint32 could overflow */
        for (; i + 8 <= e; i += 8) for (int q = 0; q < 8; q++) h8[q][a[i + q]]++;
        for (; i < e; i++) h8[0][a[i]]++;
        for (int k = 0; k < 256; k++) { for (int q = 0; q < 8; q++) h[k] += h8[q][k]; }
        for (int q = 0; q < 8; q++) for (int k = 0; k < 256; k++) h8[q][k] = 0;
    }
}

int ink_map_u8(const uint8_t *strip, long n, float *out, double paper_pct, double ink_pct, double min_contrast,
               double dark_median) {
    int64_t h[256], cum[256], hr[256];
    if (n <= 0) return -1;
    hist_u8(strip, n, h);
    int64_t c = 0;
    for (int k = 0; k < 256; k++) { c += h[k]; cum[k] = c; }
    int inv = pct(cum, n, 50.0) < dark_median;
    if (inv) {
        for (int k = 0; k < 256; k++) hr[k] = h[255 - k];
        c = 0;
        for (int k = 0; k < 256; k++) { c += hr[k]; cum[k] = c; }
    }
    double paper = pct(cum, n, paper_pct);
    double ink = pct(cum, n, ink_pct);
    if (paper - min_contrast < ink) ink = paper - min_contrast;
    float p32 = (float)paper, d32 = (float)(paper - ink), lut[256];
    for (int k = 0; k < 256; k++) {
        float s = inv ? 255.0f - (float)k : (float)k;
        float v = (p32 - s) / d32;
        lut[k] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
    for (long i = 0; i < n; i++) out[i] = lut[strip[i]];
    return 0;
}

/* pipeline._skew_score: rows of the ink pixels turned by the angle (cos c, sin s computed by the caller), truncated as
   astype(int64), histogram, sum of squared counts (integers: exact in any order).  Returns -1 when out of memory. */
double skew_score(const double *ys, const double *xs, long n, double c, double s) {
    if (n <= 0) return 0.0;
    int64_t lo = 0, hi = 0;
    int64_t *yr = malloc(n * sizeof(int64_t));
    if (!yr) return -1.0;
    for (long i = 0; i < n; i++) {
        int64_t v = (int64_t)(ys[i] * c - xs[i] * s);
        yr[i] = v;
        if (i == 0 || v < lo) lo = v;
        if (i == 0 || v > hi) hi = v;
    }
    long nb = (long)(hi - lo) + 1;
    int64_t *hist = calloc(nb, sizeof(int64_t));
    if (!hist) { free(yr); return -1.0; }
    for (long i = 0; i < n; i++) hist[yr[i] - lo]++;
    double tot = 0.0;
    for (long k = 0; k < nb; k++) tot += (double)hist[k] * (double)hist[k];
    free(hist); free(yr);
    return tot;
}
