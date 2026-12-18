/* WordGraph neighbours: wordgraph.neighbours in C.  Float32 arithmetic as NumPy does it (no FMA contraction, built
   with -ffp-contract=off; hypotf), the K_NEAR / K_ROW / K_COL smallest finite distances per word (ties: lower index
   first, where NumPy's argpartition leaves the choice to its selection algorithm), slots = the selected neighbours in
   ascending index order, at most K.  Returns 0, or -1 when out of memory (every word then has no neighbours).

   2026-11-30 sweep (exact): each kind keeps the m smallest (d, j) pairs in lexicographic order, which is the set the
   all-pairs scan in ascending j with strict "<" insertion kept, so the visiting order no longer matters.  Words are
   visited in centre-y order outward from word i; every kind's distance is >= the vertical gap gy (near: hypot(gx, gy)
   + w >= gy, column: gy + w), and gy >= |cy_j - cy_i| - (h_i + Hmax) / 2, so once that bound (less a rounding margin)
   exceeds the current m-th distance of the near and column lists, and |cy_j - cy_i| is outside the row band
   (0.6 * h_i bounds 0.6 * min(h_i, h_j)), no farther word in that direction can enter any list. */
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float d; int j; } DJ;
static float minf(float a, float b) { return a < b ? a : b; }
static float maxf(float a, float b) { return a > b ? a : b; }

static const float *g_cy;
static int cmp_cy(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    if (g_cy[i] < g_cy[j]) return -1;
    if (g_cy[i] > g_cy[j]) return 1;
    return (i > j) - (i < j);
}

/* (d, j) < (e, k) lexicographically */
static int lt(float d, int j, float e, int k) { return d < e || (d == e && j < k); }

static void visit(const float *u, const float *cx, const float *cy, const float *h, int i, int j, const int mm[3],
                  DJ *lst[3], int cnt[3]) {
    const float *ui = u + 4 * i, *uj = u + 4 * j;
    float gx = maxf(0.0f, maxf(uj[0] - ui[2], ui[0] - uj[2]));
    float gy = maxf(0.0f, maxf(uj[1] - ui[3], ui[1] - uj[3]));
    float dc = hypotf(cx[j] - cx[i], cy[j] - cy[i]);
    int row = fabsf(cy[j] - cy[i]) < 0.6f * minf(h[j], h[i]);
    int colb = (minf(ui[2], uj[2]) - maxf(ui[0], uj[0])) > 0.0f || fabsf(cx[j] - cx[i]) < 1.0f;
    float w = 0.01f * dc;
    float d3[3] = {hypotf(gx, gy) + w, gx + w, gy + w}; int ok3[3] = {1, row, colb};
    for (int k = 0; k < 3; k++) {
        int m = mm[k];
        if (!ok3[k] || m <= 0) continue;
        DJ *L = lst[k]; int c = cnt[k]; float d = d3[k];
        if (c == m && !lt(d, j, L[c - 1].d, L[c - 1].j)) continue;
        int p = c < m ? c : m - 1;
        while (p > 0 && lt(d, j, L[p - 1].d, L[p - 1].j)) { L[p] = L[p - 1]; p--; }
        L[p].d = d; L[p].j = j;
        if (c < m) cnt[k] = c + 1;
    }
}

/* the m-th distance of a list (+inf while it is not full) */
static float thr(const DJ *L, int c, int m) { return (m > 0 && c == m) ? L[m - 1].d : INFINITY; }

int wg_neighbours(const float *u, int n, int K, int kn, int kr, int kc, long long *nb, unsigned char *nbm, float *kind) {
    for (long o = 0; o < (long)n * K; o++) {   /* padding slots: the word itself, masked, no kind */
        nb[o] = o / K; nbm[o] = 0; for (int f = 0; f < 3; f++) kind[o * 3 + f] = 0;
    }
    int m1 = n > 0 ? n : 1;
    float *cx = malloc(sizeof(float) * m1), *cy = malloc(sizeof(float) * m1), *h = malloc(sizeof(float) * m1);
    int *ord = malloc(sizeof(int) * m1), *pos = malloc(sizeof(int) * m1);
    float *pre = malloc(sizeof(float) * m1), *suf = malloc(sizeof(float) * m1);   /* max raw height at sorted positions <= p / >= p */
    int take[3] = {kn, kr, kc}, mm[3];
    for (int k = 0; k < 3; k++) mm[k] = take[k] < n - 1 ? take[k] : n - 1;
    int tot = kn + kr + kc + 1;
    DJ *lst[3]; for (int k = 0; k < 3; k++) lst[k] = malloc(sizeof(DJ) * (size_t)(tot > 1 ? tot : 1));
    int *selj = malloc(sizeof(int) * tot), *idx = malloc(sizeof(int) * tot);
    unsigned char *selk = malloc((size_t)tot * 3);
    int ok = cx && cy && h && ord && pos && pre && suf && lst[0] && lst[1] && lst[2] && selj && idx && selk;
    float hmax = 0.0f, cmax = 0.0f;
    for (int i = 0; ok && i < n; i++) {
        const float *a = u + 4 * i;
        cx[i] = (a[0] + a[2]) / 2.0f; cy[i] = (a[1] + a[3]) / 2.0f;
        float hh = a[3] - a[1]; h[i] = hh < 0.3f ? 0.3f : hh;
        if (hh > hmax) hmax = hh;
        for (int q = 0; q < 4; q++) if (fabsf(a[q]) > cmax) cmax = fabsf(a[q]);
        ord[i] = i;
    }
    float eps = 1e-3f + 1e-5f * cmax;   /* rounding margin for the bound (float32 sums / differences of coordinates) */
    if (ok && n > 1) {
        g_cy = cy; qsort(ord, n, sizeof(int), cmp_cy);
        for (int p = 0; p < n; p++) pos[ord[p]] = p;
        /* 11-30 night: the bound uses the tallest word still ahead in that direction instead of the page's tallest (the same
           lower bound on gy for every word beyond p, so the same lists, fewer visits) */
        for (int p = 0; p < n; p++) {
            const float *a = u + 4 * ord[p]; float hh = a[3] - a[1]; if (hh < 0.0f) hh = 0.0f;
            pre[p] = p == 0 ? hh : (hh > pre[p - 1] ? hh : pre[p - 1]);
        }
        for (int p = n - 1; p >= 0; p--) {
            const float *a = u + 4 * ord[p]; float hh = a[3] - a[1]; if (hh < 0.0f) hh = 0.0f;
            suf[p] = p == n - 1 ? hh : (hh > suf[p + 1] ? hh : suf[p + 1]);
        }
    }
    for (int i = 0; ok && n > 1 && i < n; i++) {
        int cnt[3] = {0, 0, 0};
        float hi = u[4 * i + 3] - u[4 * i + 1]; if (hi < 0.0f) hi = 0.0f;
        float band = 0.6f * h[i];
        for (int dir = -1; dir <= 1; dir += 2) {
            for (int p = pos[i] + dir; p >= 0 && p < n; p += dir) {
                int j = ord[p];
                float dy = fabsf(cy[j] - cy[i]);
                float half = (hi + (dir > 0 ? suf[p] : pre[p])) / 2.0f;   /* every word from p on in this direction is <= that tall */
                if (dy >= band + eps) {
                    float lb = dy - half - eps, tn = thr(lst[0], cnt[0], mm[0]);
                    if (lb > maxf(tn, thr(lst[2], cnt[2], mm[2]))) break;
                    if (lb > tn) {   /* 11-30 night: past the near bound and the row band only the column list can take j:
                                        a word that does not overlap i in x (visit's own column test) is skipped unvisited */
                        const float *ui = u + 4 * i, *uj = u + 4 * j;
                        if (!((minf(ui[2], uj[2]) - maxf(ui[0], uj[0])) > 0.0f || fabsf(cx[j] - cx[i]) < 1.0f)) continue;
                    }
                }
                visit(u, cx, cy, h, i, j, mm, lst, cnt);
            }
        }
        int ns = 0;
        for (int k = 0; k < 3; k++)
            for (int q = 0; q < cnt[k]; q++) {
                if (!isfinite(lst[k][q].d)) continue;
                int j = lst[k][q].j, f = -1;
                for (int s = 0; s < ns; s++) if (selj[s] == j) { f = s; break; }
                if (f < 0) { f = ns++; selj[f] = j; selk[3 * f] = selk[3 * f + 1] = selk[3 * f + 2] = 0; }
                selk[3 * f + k] = 1;
            }
        for (int s = 0; s < ns; s++) idx[s] = s;   /* slots in ascending neighbour index */
        for (int a = 1; a < ns; a++) { int v = idx[a], b = a; while (b > 0 && selj[idx[b - 1]] > selj[v]) { idx[b] = idx[b - 1]; b--; } idx[b] = v; }
        for (int s = 0; s < ns && s < K; s++) {
            int f = idx[s]; long o = (long)i * K + s;
            nb[o] = selj[f]; nbm[o] = 1;
            for (int g = 0; g < 3; g++) kind[o * 3 + g] = selk[3 * f + g];
        }
    }
    for (int k = 0; k < 3; k++) free(lst[k]);
    free(cx); free(cy); free(h); free(ord); free(pos); free(pre); free(suf); free(selj); free(idx); free(selk);
    return ok ? 0 : -1;
}
