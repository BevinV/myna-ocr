/* textlines.segments' line clustering in C (2026-11-30), the same float arithmetic as the NumPy loop (double for the bands, float32
   for _med32's mean of two middle values; built with -ffp-contract=off).  Words are visited in `order`; a word joins, among the last
   40 open lines, the one it overlaps most (ties: the latest line), unless tallness rules forbid; else it opens a line.  A line's band
   follows its words' median y0 / y1 / height.  out_line[k] = the line of the k-th visited word.  Returns the line count, -1 on OOM. */
#include <stdlib.h>
#include <math.h>

typedef struct { double *v; int n, cap; } Vec;
static int vins(Vec *a, double x) {           /* bisect.insort: after equal values */
    if (a->n == a->cap) { int c = a->cap ? 2 * a->cap : 4; double *p = realloc(a->v, sizeof(double) * c); if (!p) return -1; a->v = p; a->cap = c; }
    int lo = 0, hi = a->n;
    while (lo < hi) { int mid = (lo + hi) / 2; if (x < a->v[mid]) hi = mid; else lo = mid + 1; }
    for (int k = a->n; k > lo; k--) a->v[k] = a->v[k - 1];
    a->v[lo] = x; a->n++; return 0;
}
static double med32(const Vec *a) {
    int n = a->n;
    if (n % 2) return a->v[n / 2];
    float s = (float)a->v[n / 2 - 1] + (float)a->v[n / 2];
    return (double)(s / 2.0f);
}

int tl_cluster(int n, const long long *order, const double *fy0, const double *fy1, const double *fh, const unsigned char *tall,
               double overlap, double tall_join, int window, int *out_line) {
    double *B0 = malloc(sizeof(double) * (n ? n : 1)), *B1 = malloc(sizeof(double) * (n ? n : 1)), *BH = malloc(sizeof(double) * (n ? n : 1));
    unsigned char *LT = malloc(n ? n : 1);
    Vec *a0 = calloc(n ? n : 1, sizeof(Vec)), *a1 = calloc(n ? n : 1, sizeof(Vec)), *ah = calloc(n ? n : 1, sizeof(Vec));
    int nl = 0, err = !(B0 && B1 && BH && LT && a0 && a1 && ah);
    for (int k = 0; !err && k < n; k++) {
        long long i = order[k];
        double y0 = fy0[i], y1 = fy1[i];
        double h = y1 - y0; if (h < 1e-3) h = 1e-3;
        int lo = nl - (window - 1); if (lo < 0) lo = 0;
        int best = -1; double bestv = -INFINITY;
        int ti = tall[i];
        for (int L = nl - 1; L >= lo; L--) {   /* from the latest line: the first maximum met wins (= argmax over the reversed slice) */
            double bh = BH[L];
            double mn = h < bh ? h : bh;
            double ok = (y1 < B1[L] ? y1 : B1[L]) - (y0 > B0[L] ? y0 : B0[L]);
            int lt = LT[L];
            double mx = h > bh ? h : bh;
            int skip = (ti | lt) && !(ti && lt && (mx <= tall_join * mn));
            int good = !skip && (ok >= overlap * mn) && (ok > 0.0);
            if (good && ok > bestv) { bestv = ok; best = L; }
        }
        if (best < 0) {
            B0[nl] = y0; B1[nl] = y1; BH[nl] = h; LT[nl] = (unsigned char)ti;
            if (vins(&a0[nl], fy0[i]) || vins(&a1[nl], fy1[i]) || vins(&ah[nl], fh[i])) { err = 1; break; }
            out_line[k] = nl++;
        } else {
            if (vins(&a0[best], fy0[i]) || vins(&a1[best], fy1[i]) || vins(&ah[best], fh[i])) { err = 1; break; }
            B0[best] = med32(&a0[best]); B1[best] = med32(&a1[best]); BH[best] = med32(&ah[best]);
            out_line[k] = best;
        }
    }
    for (int L = 0; a0 && a1 && ah && L < n; L++) { free(a0[L].v); free(a1[L].v); free(ah[L].v); }
    free(a0); free(a1); free(ah); free(B0); free(B1); free(BH); free(LT);
    return err ? -1 : nl;
}
