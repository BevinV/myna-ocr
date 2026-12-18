/* wordgraph._widest_gap's gaps in C (11-30 night): for every slot (i, nb[i, k]) whose two words share a text line, the
   widest whitespace between neighbouring words from one to the other along the line's x order (ids sorted by left edge,
   stable): gap_t = max(left[t + 1] - max(right[0..t]), 0) in float32, the slot's value = max of gap_t over the run between
   the two positions (0 for the same position).  raw[i, k] = that value, flag[i, k] = 1 on a shared line; the caller applies
   np.log1p (kept in NumPy).  Returns 0, -1 when out of memory. */
#include <stdint.h>
#include <stdlib.h>

static const float *g_x; static const int64_t *g_line;
static int cmp_lx(const void *p, const void *q) {   /* (line, x, index): the per-line stable sort by x */
    long a = *(const long *)p, b = *(const long *)q;
    if (g_line[a] != g_line[b]) return g_line[a] < g_line[b] ? -1 : 1;
    if (g_x[4 * a] < g_x[4 * b]) return -1;
    if (g_x[4 * a] > g_x[4 * b]) return 1;
    return (a > b) - (a < b);
}

int widest_gap(const float *u, long n, const int64_t *line, const int64_t *nb, long K, float *raw, unsigned char *flag) {
    long *ord = malloc(sizeof(long) * (n > 0 ? n : 1)), *pos = malloc(sizeof(long) * (n > 0 ? n : 1));
    float *gap = malloc(sizeof(float) * (n > 0 ? n : 1));
    if (!ord || !pos || !gap) { free(ord); free(pos); free(gap); return -1; }
    for (long i = 0; i < n; i++) ord[i] = i;
    g_x = u; g_line = line; qsort(ord, n, sizeof(long), cmp_lx);
    /* gap[p] for sorted position p (gap between p and p + 1 inside one line); pos[i] = sorted position of word i */
    for (long s = 0; s < n;) {
        long e = s; while (e < n && line[ord[e]] == line[ord[s]]) e++;
        float right = 0.0f;
        for (long p = s; p < e; p++) {
            pos[ord[p]] = p;
            float r2 = u[4 * ord[p] + 2];
            right = (p == s || r2 > right) ? r2 : right;   /* np.maximum.accumulate(right edges)[p] */
            if (p + 1 < e) {
                float d = u[4 * ord[p + 1]] - right;
                gap[p] = d >= 0.0f ? d : 0.0f;   /* np.maximum(left[p + 1] - right[p], 0) */
            }
        }
        s = e;
    }
    for (long i = 0; i < n; i++)
        for (long k = 0; k < K; k++) {
            long j = (long)nb[i * K + k], o = i * K + k;
            if (line[i] != line[j]) { flag[o] = 0; raw[o] = 0.0f; continue; }
            long a = pos[i], b = pos[j]; if (a > b) { long t = a; a = b; b = t; }
            float m = 0.0f;
            if (a < b) { m = gap[a]; for (long p = a + 1; p < b; p++) if (gap[p] > m) m = gap[p]; }
            flag[o] = 1; raw[o] = m;
        }
    free(ord); free(pos); free(gap);
    return 0;
}
