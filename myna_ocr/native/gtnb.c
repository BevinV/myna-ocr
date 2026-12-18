/* glyphtree.neighbours in C (2026-11-30): per node the K_NEAR smallest d_near = hypot(gx, gy) + 0.001 |x0_j - x0_i| and the K_LEFT
   smallest d_left = max(0, x0_i - x1_j) over nodes j left of i (x0_j < x0_i) whose vertical overlap > -0.1 max(h_i, 0.5); float32 as
   NumPy 2 computes it (-ffp-contract=off).  Ties: lower index first (NumPy's argpartition leaves them to its selection algorithm).
   Slots: the selected nodes in ascending index, at most K.  Padding slots: the node itself, masked. */
#include <math.h>
#include <stdlib.h>

typedef struct { float d; int j; } DJ;
static int lt(float d, int j, float e, int k) { return d < e || (d == e && j < k); }
static void ins(DJ *L, int *cnt, int m, float d, int j) {
    int c = *cnt;
    if (c == m && !lt(d, j, L[c - 1].d, L[c - 1].j)) return;
    int p = c < m ? c : m - 1;
    while (p > 0 && lt(d, j, L[p - 1].d, L[p - 1].j)) { L[p] = L[p - 1]; p--; }
    L[p].d = d; L[p].j = j;
    if (c < m) *cnt = c + 1;
}

int gt_neighbours(const float *b, const float *h, int n, int K, int kn, int kl, long long *nb, unsigned char *nbm, float *kind) {
    for (long o = 0; o < (long)n * K; o++) { nb[o] = o / K; nbm[o] = 0; kind[2 * o] = kind[2 * o + 1] = 0.0f; }
    if (n <= 1) return 0;
    int mn = kn < n - 1 ? kn : n - 1, ml = kl < n - 1 ? kl : n - 1;
    DJ *Ln = malloc(sizeof(DJ) * (mn > 0 ? mn : 1)), *Ll = malloc(sizeof(DJ) * (ml > 0 ? ml : 1));
    int *sj = malloc(sizeof(int) * (kn + kl + 1)); unsigned char *sk = malloc(2 * (kn + kl + 1));
    if (!Ln || !Ll || !sj || !sk) { free(Ln); free(Ll); free(sj); free(sk); return -1; }
    for (int i = 0; i < n; i++) {
        const float *bi = b + 4 * i;
        float hhi = h[i] > 0.5f ? h[i] : 0.5f;
        float vthr = -0.1f * hhi;
        int cn = 0, cl = 0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            const float *bj = b + 4 * j;
            float a1 = bj[0] - bi[2], a2 = bi[0] - bj[2]; float gx = a1 > a2 ? a1 : a2; if (!(gx > 0.0f)) gx = gx > 0.0f ? gx : 0.0f;
            float c1 = bj[1] - bi[3], c2 = bi[1] - bj[3]; float gy = c1 > c2 ? c1 : c2; if (!(gy > 0.0f)) gy = gy > 0.0f ? gy : 0.0f;
            float dx = bj[0] - bi[0]; if (dx < 0) dx = -dx;
            float dn = hypotf(gx, gy) + 0.001f * dx;
            if (mn > 0) ins(Ln, &cn, mn, dn, j);
            float lo = (bj[3] < bi[3] ? bj[3] : bi[3]) - (bj[1] > bi[1] ? bj[1] : bi[1]);
            if (ml > 0 && lo > vthr && bj[0] < bi[0]) {
                float dl = bi[0] - bj[2]; if (!(dl > 0.0f)) dl = 0.0f;
                ins(Ll, &cl, ml, dl, j);
            }
        }
        int ns = 0;
        for (int q = 0; q < cn + cl; q++) {
            int k = q < cn ? 0 : 1; DJ e = q < cn ? Ln[q] : Ll[q - cn];
            if (!isfinite(e.d)) continue;
            int f = -1;
            for (int s = 0; s < ns; s++) if (sj[s] == e.j) { f = s; break; }
            if (f < 0) { f = ns++; sj[f] = e.j; sk[2 * f] = sk[2 * f + 1] = 0; }
            sk[2 * f + k] = 1;
        }
        for (int a = 1; a < ns; a++) { int v = sj[a]; unsigned char k0 = sk[2 * a], k1 = sk[2 * a + 1]; int c = a;
            while (c > 0 && sj[c - 1] > v) { sj[c] = sj[c - 1]; sk[2 * c] = sk[2 * c - 2]; sk[2 * c + 1] = sk[2 * c - 1]; c--; }
            sj[c] = v; sk[2 * c] = k0; sk[2 * c + 1] = k1; }
        for (int s = 0; s < ns && s < K; s++) {
            long o = (long)i * K + s; nb[o] = sj[s]; nbm[o] = 1; kind[2 * o] = sk[2 * s]; kind[2 * o + 1] = sk[2 * s + 1];
        }
    }
    free(Ln); free(Ll); free(sj); free(sk);
    return 0;
}
