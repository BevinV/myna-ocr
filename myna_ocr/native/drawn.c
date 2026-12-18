/* pdfpage._drawn in C: whether each character's glyph box shows on the rendered page.  Same arithmetic as
   the Python loop: float32 centre test, int() truncation of x0 / y0, ceil of x1 / y1, a 1-pixel margin, contrast =
   max - min of the box >= min_contrast.  skip[i] (spaces) -> drawn. */
#include <math.h>
#include <stdint.h>

void drawn(const uint8_t *gray, int H, int W, const float *tight, const uint8_t *skip, int n, int min_contrast,
           uint8_t *out) {
    for (int i = 0; i < n; i++) {
        out[i] = 1;
        if (skip[i]) continue;
        float x0 = tight[4 * i], y0 = tight[4 * i + 1], x1 = tight[4 * i + 2], y1 = tight[4 * i + 3];
        float cx = (x0 + x1) / 2.0f, cy = (y0 + y1) / 2.0f;
        if (!(0 <= cx && cx < (float)W && 0 <= cy && cy < (float)H)) { out[i] = 0; continue; }
        /* clamped before the casts (a float beyond int range is undefined behaviour); same boxes as Python's ints */
        x0 = fminf(fmaxf(x0, -2.0f), (float)W + 2.0f); x1 = fminf(fmaxf(x1, -2.0f), (float)W + 2.0f);
        y0 = fminf(fmaxf(y0, -2.0f), (float)H + 2.0f); y1 = fminf(fmaxf(y1, -2.0f), (float)H + 2.0f);
        int a0 = (int)x0 - 1, b0 = (int)y0 - 1;
        if (a0 < 0) a0 = 0;
        if (b0 < 0) b0 = 0;
        int a1 = (int)ceilf(x1) + 1, b1 = (int)ceilf(y1) + 1;
        if (a1 > W) a1 = W;
        if (b1 > H) b1 = H;
        if (a1 <= a0 || b1 <= b0) continue;
        int mx = 0, mn = 255;
        for (int y = b0; y < b1; y++) {
            const uint8_t *r = gray + (long)y * W;
            for (int x = a0; x < a1; x++) { int v = r[x]; if (v > mx) mx = v; if (v < mn) mn = v; }
        }
        out[i] = (mx - mn) >= min_contrast;
    }
}
