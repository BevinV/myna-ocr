/* crop.straighten's sampler in C: cv2.remap(gray, mapx, mapy, INTER_LINEAR, BORDER_CONSTANT, 255) for the maps
   mapx[r, c] = xs0 + c, mapy[r, c] = yc[c] + (r - half), uint8, done the way OpenCV 4.x does it for float maps:
   X = round-half-even(mapx * 32), Y likewise (INTER_BITS 5); source pixel (X >> 5, Y >> 5), fractions (X & 31, Y & 31);
   fixed-point bilinear weights (1 - a)(1 - b) ... * 32768 (exact: multiples of 1 / 1024), the sum + 16384 >> 15,
   saturated; a neighbour outside the image reads the border value.  The weights table is built the OpenCV way
   (saturate to short, then the sum fix-up) and checked against cv2.remap byte for byte (straighten_eq.py).
   Built with -ffp-contract=off. */
#include <math.h>
#include <stdint.h>
#include <string.h>

static short WT[32 * 32 * 4 + 8];   /* flat like OpenCV's BilinearTab_i (+ slack: its fix-up scan reads past an entry) */
static int W_ok = 0;

static short sat_s(int v) { return (short)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }

static void init_tab(void) {   /* OpenCV 4.x initInterTab2D(INTER_LINEAR, fixpt), ksize 2, filled in order */
    memset(WT, 0, sizeof WT);
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++) {
            short *t = WT + (i * 32 + j) * 4; int isum = 0;
            float ty[2] = {1.f - (float)i / 32.0f, (float)i / 32.0f}, tx[2] = {1.f - (float)j / 32.0f, (float)j / 32.0f};
            for (int k1 = 0; k1 < 2; k1++)
                for (int k2 = 0; k2 < 2; k2++) {
                    float v = ty[k1] * tx[k2];
                    t[k1 * 2 + k2] = sat_s((int)lrintf(v * 32768.0f)); isum += t[k1 * 2 + k2];
                }
            if (isum != 32768) {   /* OpenCV's fix-up as written: ksize2 = 1, k1, k2 in 1..2 -> flat 3, 4, 5, 6 */
                int diff = isum - 32768, Mk = 3, mk = 3;
                for (int k1 = 1; k1 < 3; k1++)
                    for (int k2 = 1; k2 < 3; k2++) {
                        int q = k1 * 2 + k2;
                        if (t[q] < t[mk]) mk = q; else if (t[q] > t[Mk]) Mk = q;
                    }
                if (diff < 0) t[Mk] = (short)(t[Mk] - diff); else t[mk] = (short)(t[mk] - diff);
            }
        }
    W_ok = 1;
}

/* gray: rows x cols uint8 with row stride `stride` bytes; out: (2 * half + 1) x n uint8 */
int straighten_u8(const uint8_t *gray, long rows, long cols, long stride, float xs0, const float *yc, long n, int half,
                  uint8_t *out, int border) {
    if (!W_ok) init_tab();
    long R = 2L * half + 1;
    for (long r = 0; r < R; r++) {
        uint8_t *o = out + r * n; float dr = (float)(r - half);
        for (long c = 0; c < n; c++) {
            int X = (int)lrintf((xs0 + (float)c) * 32.0f);
            int sx = X >> 5, fx = X & 31;
            int Y = (int)lrintf((yc[c] + dr) * 32.0f);
            int sy = Y >> 5, fy = Y & 31;
            const short *w = WT + (fy * 32 + fx) * 4;
            int v;
            if ((unsigned long)sx < (unsigned long)(cols - 1) && (unsigned long)sy < (unsigned long)(rows - 1)) {
                const uint8_t *S = gray + sy * stride + sx;
                v = S[0] * w[0] + S[1] * w[1] + S[stride] * w[2] + S[stride + 1] * w[3];
            } else if (sx >= cols || sx + 1 < 0 || sy >= rows || sy + 1 < 0) {
                o[c] = (uint8_t)border; continue;
            } else {
                int in0 = sx >= 0 && sx < cols, in1 = sx + 1 >= 0 && sx + 1 < cols, j0 = sy >= 0 && sy < rows, j1 = sy + 1 >= 0 && sy + 1 < rows;
                int v0 = in0 && j0 ? gray[sy * stride + sx] : border, v1 = in1 && j0 ? gray[sy * stride + sx + 1] : border;
                int v2 = in0 && j1 ? gray[(sy + 1) * stride + sx] : border, v3 = in1 && j1 ? gray[(sy + 1) * stride + sx + 1] : border;
                v = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
            }
            v = (v + (1 << 14)) >> 15;
            o[c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
    return 0;
}


/* ---- fused crop: sample + histogram + light-type test + ink map (crop.ink_map(crop.straighten(...))) ---- */
static int search_right(const int64_t *cum, double v) { int k = 0; while (k < 256 && (double)cum[k] <= v) k++; return k; }
static double pct(const int64_t *cum, long n, double q) {
    double pos = ((double)(n - 1) * q) / 100.0, lo = floor(pos);
    long lo_i = (long)lo, hi_i = lo_i + 1 < n - 1 ? lo_i + 1 : n - 1;
    int vlo = search_right(cum, (double)lo_i), vhi = search_right(cum, (double)hi_i);
    return (double)vlo + (double)(vhi - vlo) * (pos - (double)lo_i);
}

static inline uint8_t sample_px(const uint8_t *gray, long rows, long cols, long stride, int X, int Y, int border) {
    int sx = X >> 5, fx = X & 31, sy = Y >> 5, fy = Y & 31;
    const short *w = WT + (fy * 32 + fx) * 4; int v;
    if ((unsigned long)sx < (unsigned long)(cols - 1) && (unsigned long)sy < (unsigned long)(rows - 1)) {
        const uint8_t *S = gray + sy * stride + sx;
        v = S[0] * w[0] + S[1] * w[1] + S[stride] * w[2] + S[stride + 1] * w[3];
    } else if (sx >= cols || sx + 1 < 0 || sy >= rows || sy + 1 < 0) {
        return (uint8_t)border;
    } else {
        int in0 = sx >= 0 && sx < cols, in1 = sx + 1 >= 0 && sx + 1 < cols, j0 = sy >= 0 && sy < rows, j1 = sy + 1 >= 0 && sy + 1 < rows;
        int v0 = in0 && j0 ? gray[sy * stride + sx] : border, v1 = in1 && j0 ? gray[sy * stride + sx + 1] : border;
        int v2 = in0 && j1 ? gray[(sy + 1) * stride + sx] : border, v3 = in1 && j1 ? gray[(sy + 1) * stride + sx + 1] : border;
        v = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    }
    v = (v + (1 << 14)) >> 15;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* tmp: (2 half + 1) x n uint8 scratch (the strip), out: same shape float32.  light_type: crop.LIGHT_TYPE.
   Returns 0, or -1 (n or rows of the strip 0: caller falls back). */
int strip_ink(const uint8_t *gray, long rows, long cols, long stride, float xs0, const float *yc, long n, int half, int border,
              uint8_t *tmp, float *out, double paper_pct, double ink_pct, double min_contrast, double dark_median, int light_type,
              int *colX, int *colY0, unsigned char *fast, double dp_light, int *cand) {
    if (!W_ok) init_tab();
    long R = 2L * half + 1, N = R * n;
    if (n <= 0 || R <= 0) return -1;
    for (long c = 0; c < n; c++) {
        colX[c] = (int)lrintf((xs0 + (float)c) * 32.0f);
        float y = yc[c]; int k; frexpf(y, &k);
        /* yc + d exact for every integer |d| <= half when |yc| + half < 2^k (and |yc| < 2^23): then Y(d) = Y(0) + 32 d */
        fast[c] = (y == 0.0f) || (fabsf(y) < 8388608.0f && (double)fabsf(y) + (double)half < ldexp(1.0, k));
        colY0[c] = (int)lrintf((y + (float)(-half)) * 32.0f);
    }
    int64_t h4[4][256]; memset(h4, 0, sizeof h4);
    /* columns on the exact fast path whose whole run of rows is inside the image (no border reads): source offset at
       row 0 in colY0 (reused), weights index in colX (reused); others keep the general per-pixel path */
    for (long c = 0; c < n; c++) {
        int X = colX[c], sx = X >> 5, Y0 = colY0[c], sy0 = Y0 >> 5;
        if (fast[c] && sx >= 0 && sx < cols - 1 && sy0 >= 0 && sy0 + R - 1 < rows - 1) {
            fast[c] = 2; colY0[c] = sy0 * (int)stride + sx; colX[c] = ((Y0 & 31) * 32 + (X & 31)) * 4;
        }
    }
    for (long c = 0; c < n; c++) {
        if (fast[c] == 2) {   /* column-major: the source column walked down once, each row's lower pair reused */
            const uint8_t *S = gray + colY0[c]; const short *w = WT + colX[c]; uint8_t *o = tmp + c;
            int w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            if (w1 == 0 && w3 == 0) {
                int a = S[0];
                for (long r = 0; r < R; r++) {
                    int b = S[(r + 1) * stride];
                    int t = (a * w0 + b * w2 + (1 << 14)) >> 15;
                    uint8_t v = (uint8_t)(t < 0 ? 0 : t > 255 ? 255 : t);
                    o[r * n] = v; a = b;
                }
            } else {
                for (long r = 0; r < R; r++) {
                    const uint8_t *P = S + r * stride;
                    int t = (P[0] * w0 + P[1] * w1 + P[stride] * w2 + P[stride + 1] * w3 + (1 << 14)) >> 15;
                    uint8_t v = (uint8_t)(t < 0 ? 0 : t > 255 ? 255 : t);
                    o[r * n] = v;
                }
            }
        } else {
            for (long r = 0; r < R; r++) {
                int Y = fast[c] ? colY0[c] + 32 * (int)r : (int)lrintf((yc[c] + (float)(r - half)) * 32.0f);
                uint8_t v = sample_px(gray, rows, cols, stride, colX[c], Y, border);
                tmp[r * n + c] = v;
            }
        }
    }
    {   /* histogram of the strip: 8 interleaved count tables (paper pixels repeat one value) */
        uint32_t h8[8][256]; memset(h8, 0, sizeof h8); long i = 0;
        for (; i + 8 <= N; i += 8)
            for (int q = 0; q < 8; q++) h8[q][tmp[i + q]]++;
        for (; i < N; i++) h8[0][tmp[i]]++;
        for (int k = 0; k < 256; k++) { int64_t t = 0; for (int q = 0; q < 8; q++) t += h8[q][k]; h4[0][k] = t; }
    }
    int64_t h[256], cum[256], hr[256], c0 = 0;
    for (int k = 0; k < 256; k++) { h[k] = h4[0][k] + h4[1][k] + h4[2][k] + h4[3][k]; c0 += h[k]; cum[k] = c0; }
    if (cand) {   /* 12-05: pipeline._dual_polarity's candidate test on this very strip (was a second straighten + histogram
                     in Python, ~15-27 ms / page): median >= dark_median, light tail >= dp_light, dark tail >= 0.5 % */
        *cand = 0;
        if (N >= 64) {
            int md = 0; while (md < 256 && cum[md] < N / 2) md++;
            if (md >= (int)dark_median) {
                int64_t dk = 0, lt = 0;
                for (int k = 0; k < (md - 40 > 0 ? md - 40 : 0); k++) dk += h[k];
                for (int k = (md + 41 < 256 ? md + 41 : 256); k < 256; k++) lt += h[k];
                *cand = ((double)lt / (double)N) >= dp_light && ((double)dk / (double)N) >= 0.005;
            }
        }
    }
    int flip = light_type == 2;   /* 12-04: light_type 2 = forced flip (dual-polarity re-read) */
    if (!flip && light_type && N >= 64) {   /* crop._light_on_mid */
        int med = 0; while (med < 256 && cum[med] < N / 2) med++;   /* np.searchsorted(cum, n // 2) (side left) */
        if (med >= (int)dark_median) {
            int64_t dk = 0, lt = 0;
            for (int k = 0; k < (med - 40 > 0 ? med - 40 : 0); k++) dk += h[k];
            for (int k = (med + 41 < 256 ? med + 41 : 256); k < 256; k++) lt += h[k];
            flip = ((double)dk / (double)N) < 0.005 && ((double)lt / (double)N) >= 0.03;
        }
    }
    if (flip) {   /* the strip is 255 - strip from here on: histogram reversed, the table indexed by 255 - s */
        for (int k = 0; k < 256; k++) hr[k] = h[255 - k];
        c0 = 0; for (int k = 0; k < 256; k++) { h[k] = hr[k]; c0 += h[k]; cum[k] = c0; }
    }
    int inv = !flip && pct(cum, N, 50.0) < dark_median;   /* crop.ink_map_u8 from here; 12-04: never a second inversion after the light-type flip (it undid the flip for grounds > 155) */
    if (inv) {
        for (int k = 0; k < 256; k++) hr[k] = h[255 - k];
        c0 = 0; for (int k = 0; k < 256; k++) { c0 += hr[k]; cum[k] = c0; }
    }
    double paper = pct(cum, N, paper_pct), ink = pct(cum, N, ink_pct);
    if (paper - min_contrast < ink) ink = paper - min_contrast;
    float p32 = (float)paper, d32 = (float)(paper - ink), lut[256], L[256];
    for (int k = 0; k < 256; k++) {
        float s = inv ? 255.0f - (float)k : (float)k, v = (p32 - s) / d32;
        lut[k] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
    for (int k = 0; k < 256; k++) L[k] = flip ? lut[255 - k] : lut[k];
    for (long i = 0; i < N; i++) out[i] = L[tmp[i]];
    return 0;
}
