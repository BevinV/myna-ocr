/* detect.decode's per-component body in C (11-30 night), bit-identical to the NumPy code:
   points sorted by component label (stable, row-major inside a component) with their height hh = exp(out[2]), centre y,
   x and score (float32); per component with >= min_area points (x, y float64 as in decode): H = the H_PCT (60) percentile of hh (NumPy's 'linear'
   method in float32, _pct_sorted), score = float32 mean of the scores (NumPy's pairwise float32 sum in 8192-element
   buffers, from 0, / n), the x range, nb = max(1, rint((x1 - x0) / max(4, H / 2))) bins, the float32 bin of every point,
   per-bin medians of x and y, the 3-median of the interior y, and the two end points (x0 - ext, x1 + ext).
   Writes per kept component: npt[k] (= bins + 2), H[k], score[k], and its points (x, y) consecutively in xy.
   Returns the number of kept components, or -1 when out of memory.  Built with -ffp-contract=off. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float pw(const float *a, long n) {   /* NumPy 2 FLOAT pairwise_sum */
    if (n < 8) { float r = 0.f; for (long i = 0; i < n; i++) r += a[i]; return r; }
    if (n <= 128) {
        float r[8]; long i; for (int j = 0; j < 8; j++) r[j] = a[j];
        for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    long n2 = n / 2; n2 -= n2 % 8; return pw(a, n2) + pw(a + n2, n - n2);
}
static float mean32(const float *a, long n) {
    float acc = 0.f;
    for (long i = 0; i < n; i += 8192) { long m = n - i < 8192 ? n - i : 8192; acc += pw(a + i, m); }
    return acc / (float)n;
}
static int cmpf(const void *p, const void *q) { float a = *(const float *)p, b = *(const float *)q; return (a > b) - (a < b); }
static int cmpd(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }
static double mind(double a, double b) { return a < b ? a : b; }
static double maxd(double a, double b) { return a > b ? a : b; }
static float minf(float a, float b) { return a < b ? a : b; }
static float maxf(float a, float b) { return a > b ? a : b; }

long det_lines(const int32_t *lab, const float *hh, const double *px, const double *cy, const float *sc, long n, int min_area,
               double h_pct, double end_shrink, double stride, int32_t *npt, float *Hout, float *Sout, float *xy) {
    float *v = malloc(sizeof(float) * (n > 0 ? n : 1));
    double *mx = malloc(sizeof(double) * (n > 0 ? n : 1)), *my = malloc(sizeof(double) * (n > 0 ? n : 1));
    long *bin = malloc(sizeof(long) * (n > 0 ? n : 1)), *cnt = NULL, *pos = NULL;
    if (!v || !mx || !my || !bin) { free(v); free(mx); free(my); free(bin); return -1; }
    float q = (float)h_pct / 100.0f;   /* np.true_divide(H_PCT, np.float32(100)) */
    long nk = 0, off = 0, ncap = 0;
    for (long a = 0; a < n;) {
        long b = a; while (b < n && lab[b] == lab[a]) b++;
        long m = b - a;
        if (m >= min_area) {
            /* H: percentile of the sorted heights (detect._pct_sorted) */
            memcpy(v, hh + a, sizeof(float) * m); qsort(v, m, sizeof(float), cmpf);
            float vi = (float)(m - 1) * q, prev = floorf(vi), gamma = vi - prev;
            long pi = (long)prev, ni = pi + 1 < m - 1 ? pi + 1 : m - 1;
            float A = v[pi], B = v[ni], d = B - A, H = A + d * gamma;
            if (gamma >= 0.5f) H = B - d * (1.0f - gamma);
            float S = mean32(sc + a, m);
            double x0 = px[a], x1 = px[a];
            for (long i = a + 1; i < b; i++) { x0 = mind(x0, px[i]); x1 = maxd(x1, px[i]); }
            double x0f = x0, x1f = x1, Hf = H;
            double step = stride * 2.0 > 0.5 * Hf ? stride * 2.0 : 0.5 * Hf;
            long nb = (long)rint((x1f - x0f) / step); if (nb < 1) nb = 1;
            float den = (float)(x1f - x0f > 1e-3 ? x1f - x0f : 1e-3), nbf = (float)nb;
            if (nb + 1 > ncap) {
                ncap = 2 * (nb + 1); free(cnt); free(pos);
                cnt = malloc(sizeof(long) * ncap); pos = malloc(sizeof(long) * ncap);
                if (!cnt || !pos) { free(v); free(mx); free(my); free(bin); free(cnt); free(pos); return -1; }
            }
            for (long k = 0; k <= nb; k++) cnt[k] = 0;
            for (long i = a; i < b; i++) {
                double t = (px[i] - x0) / (double)den * (double)nbf;   /* float64 points (as in decode) */
                long bi = (long)t; if (bi > nb - 1) bi = nb - 1;
                bin[i - a] = bi; cnt[bi + 1]++;
            }
            for (long k = 0; k < nb; k++) cnt[k + 1] += cnt[k];   /* cnt[k] = start of bin k */
            for (long k = 0; k < nb; k++) pos[k] = cnt[k];
            for (long i = a; i < b; i++) { long p = pos[bin[i - a]]++; mx[p] = px[i]; my[p] = cy[i]; }
            float *P = xy + 2 * off;   /* points: [0] end, bins..., [last] end */
            long np_ = 0;
            for (long k = 0; k < nb; k++) {
                long s = cnt[k], e = cnt[k + 1], r = e - s;
                if (r == 0) continue;
                qsort(mx + s, r, sizeof(double), cmpd); qsort(my + s, r, sizeof(double), cmpd);
                long lo = s + (r - 1) / 2, hi = s + r / 2;
                P[2 * (np_ + 1)] = (float)(0.5 * (mx[lo] + mx[hi])); P[2 * (np_ + 1) + 1] = (float)(0.5 * (my[lo] + my[hi])); np_++;
            }
            if (np_ >= 3) {   /* 3-median of the interior y, from the unsmoothed values */
                float pa = P[2 * 1 + 1], pb = P[2 * 2 + 1];
                for (long j = 1; j < np_ - 1; j++) {
                    float c3 = P[2 * (j + 2) + 1];
                    float med = maxf(minf(pa, pb), minf(maxf(pa, pb), c3));
                    pa = pb; pb = c3; P[2 * (j + 1) + 1] = med;
                }
            }
            double ext = end_shrink * Hf + stride / 2;
            P[0] = (float)(x0f - ext); P[1] = P[3];
            P[2 * (np_ + 1)] = (float)(x1f + ext); P[2 * (np_ + 1) + 1] = P[2 * np_ + 1];
            npt[nk] = (int32_t)(np_ + 2); Hout[nk] = H; Sout[nk] = S; nk++; off += np_ + 2;
        }
        a = b;
    }
    free(v); free(mx); free(my); free(bin); free(cnt); free(pos);
    return nk;
}
