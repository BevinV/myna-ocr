/* Lexicon CTC scoring for lexicon.py: forward() and search() of Lexicon in C, operation for operation, so every float
   comes out bit-identical: doubles, the same libm exp / log1p, no FMA contraction (built with -ffp-contract=off),
   Python dict semantics (a repeated class id: the last value wins; beams kept in insertion order) and Python's stable
   sort.  Prefix and membership tests binary-search byte-sorted UTF-8 word lists (UTF-8 byte order = code point order,
   which is Python's string order).  Not thread-safe: the beam sort uses a file-level pointer (see cmp_idx). */
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NEG (-1e9)
#define MAXL 64          /* labels per beam (longer words are never in the lists) */
#define MAXB 4096        /* candidate beams per frame */
#define FC_BUF 1024      /* bytes of a decoded word kept by fc_lower (queries are at most this long) */

static double lse(double a, double b) {
    if (a < b) { double t = a; a = b; b = t; }
    return (b - a < -30) ? a : a + log1p(exp(b - a));
}

/* frame t's value for class c: dict(zip(ids, vs)).get(c, floor) */
static double getv(const int *ids, const double *vs, int K, int c, double fl) {
    for (int j = K - 1; j >= 0; j--) if (ids[j] == c) return vs[j];
    return fl;
}

double lex_forward(const double *lb, const double *tv, const int *ti, int T, int K, const int *labels, int L) {
    int S = 2 * L + 1;
    int *ext = malloc(sizeof(int) * S); double *al = malloc(sizeof(double) * S), *nl = malloc(sizeof(double) * S);
    char *skip = malloc(S);
    if (!ext || !al || !nl || !skip) { free(ext); free(al); free(nl); free(skip); return NEG; }   /* out of memory */
    for (int s = 0; s < S; s++) ext[s] = (s % 2) ? labels[s / 2] : 0;
    for (int s = 0; s < S; s++) skip[s] = s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2];
    double fl = tv[K - 1] - 1.0;
    for (int s = 0; s < S; s++) al[s] = NEG;
    al[0] = lb[0];
    if (S > 1) al[1] = getv(ti, tv, K, ext[1], fl);
    for (int t = 1; t < T; t++) {
        const int *ids = ti + t * K; const double *vs = tv + t * K; double f = vs[K - 1] - 1.0;
        for (int s = 0; s < S; s++) {
            double v = al[s];
            if (s >= 1) v = lse(v, al[s - 1]);
            if (skip[s]) v = lse(v, al[s - 2]);
            nl[s] = NEG;
            if (v > NEG) nl[s] = v + (ext[s] == 0 ? lb[t] : getv(ids, vs, K, ext[s], f));
        }
        double *tmp = al; al = nl; nl = tmp;
    }
    double r = S > 1 ? lse(al[S - 1], al[S - 2]) : al[S - 1];
    free(ext); free(al); free(nl); free(skip);
    return r;
}

typedef struct { int n; int lab[MAXL]; double pb, pn; int llen; char low[4 * MAXL * 4]; } Beam;

static int cmpb(const char *a, int la, const char *b, int lb_) {   /* bytes compare, shorter first on a tie */
    int m = la < lb_ ? la : lb_; int c = memcmp(a, b, m);
    return c ? c : (la - lb_);
}
/* words: blob + offsets[n+1], byte-sorted */
static int is_prefix(const char *blob, const int *off, long n, const char *p, int lp) {
    long lo = 0, hi = n;               /* bisect_left(sorted, p) */
    while (lo < hi) { long mid = (lo + hi) / 2; if (cmpb(blob + off[mid], (int)(off[mid + 1] - off[mid]), p, lp) < 0) lo = mid + 1; else hi = mid; }
    return lo < n && off[lo + 1] - off[lo] >= lp && memcmp(blob + off[lo], p, lp) == 0;
}
/* p is a word of the list whose flag is set (flags NULL: every word) */
static int member(const char *blob, const int *off, long n, const unsigned char *flags, const char *p, int lp) {
    long lo = 0, hi = n;
    while (lo < hi) { long mid = (lo + hi) / 2; int c = cmpb(blob + off[mid], (int)(off[mid + 1] - off[mid]), p, lp); if (c < 0) lo = mid + 1; else if (c > 0) hi = mid; else return flags ? flags[mid] != 0 : 1; }
    return 0;
}
static int find(Beam *b, int nb, const int *lab, int n) {
    for (int i = 0; i < nb; i++) if (b[i].n == n && memcmp(b[i].lab, lab, sizeof(int) * n) == 0) return i;
    return -1;
}
static double tot(const Beam *b) { return lse(b->pb, b->pn); }

/* qsort has no context argument, so the beams being sorted are passed through this file-level pointer.  Fine while
   lex_search runs on one thread at a time (the Python caller holds the GIL around each call). */
static const Beam *SB;
static int cmp_idx(const void *x, const void *y) {   /* stable: by -lse, then insertion index */
    int i = *(const int *)x, j = *(const int *)y; double a = -tot(&SB[i]), c = -tot(&SB[j]);
    if (a < c) return -1;
    if (a > c) return 1;
    return i - j;
}

/* search(): best complete lexicon word over frames 0..T-1 -> number of labels written to out (0: none), its logp.
   letter[c] (V entries, class 0 = blank): the class may extend a word; lowb/lowo: per class (1..V-1) its lowercase
   form as UTF-8 (blob + offsets [V+1]); wb / wo: the byte-sorted word list (unused when FC is given); cflag: per word,
   whether it may be a candidate (NULL: every word). */
int fc_is_prefix(const unsigned char *fc, const int *boff, long nb, int FB, long nw, const char *p, int lp);
int fc_member(const unsigned char *fc, const int *boff, long nb, int FB, long nw, const unsigned char *flags, const char *p, int lp);

int lex_search(const double *lb, const double *tv, const int *ti, int T, int K, const unsigned char *letter, double prune,
               int beam, const char *lowb, const int *lowo, const char *wb, const int *wo, long nw,
               const unsigned char *cflag, int *out, double *out_lp,
               const unsigned char *FC, const int *FC_BOFF, long FC_NB, int FC_B, int V) {   /* FC: front-coded list (NULL: plain blob) */
    long FC_NW = nw;
    Beam *beams = malloc(sizeof(Beam) * MAXB), *nb = malloc(sizeof(Beam) * MAXB), *tmpb = malloc(sizeof(Beam) * MAXB);
    int *order = malloc(sizeof(int) * MAXB);
    if (!beams || !nb || !tmpb || !order) { free(beams); free(nb); free(tmpb); free(order); return 0; }   /* out of memory */
    int nbm = 1; beams[0].n = 0; beams[0].pb = 0.0; beams[0].pn = NEG; beams[0].llen = 0;
    for (int t = 0; t < T; t++) {
        const int *ids = ti + t * K; const double *vs = tv + t * K; double fl = vs[K - 1] - 1.0, lbt = lb[t];
        int nn = 0;
        for (int bi = 0; bi < nbm; bi++) {
            Beam *k = &beams[bi]; double pb = k->pb, pn = k->pn, tt = lse(pb, pn);
            int at = find(nb, nn, k->lab, k->n); Beam *o;
            if (at < 0) { if (nn >= MAXB) continue; o = &nb[nn++]; *o = *k; o->pb = NEG; o->pn = NEG; } else o = &nb[at];
            o->pb = lse(o->pb, tt + lbt);
            if (k->n) o->pn = lse(o->pn, pn + getv(ids, vs, K, k->lab[k->n - 1], fl));
            for (int j = 0; j < K; j++) {
                int c = ids[j]; double v = vs[j];
                if (!(c > 0 && c < V && v >= prune && letter[c])) continue;
                if (k->n >= MAXL) continue;
                int ll = (int)(lowo[c + 1] - lowo[c]);
                char s2[sizeof(k->low)]; if (k->llen + ll > (int)sizeof(s2)) continue;
                memcpy(s2, k->low, k->llen); memcpy(s2 + k->llen, lowb + lowo[c], ll);
                if (FC ? !fc_is_prefix(FC, FC_BOFF, FC_NB, FC_B, FC_NW, s2, k->llen + ll) : !is_prefix(wb, wo, nw, s2, k->llen + ll)) continue;
                int lab2[MAXL]; memcpy(lab2, k->lab, sizeof(int) * k->n); lab2[k->n] = c;
                int a2 = find(nb, nn, lab2, k->n + 1); Beam *o2;
                if (a2 < 0) { if (nn >= MAXB) continue; o2 = &nb[nn++]; o2->n = k->n + 1; memcpy(o2->lab, lab2, sizeof(int) * o2->n);
                              memcpy(o2->low, s2, k->llen + ll); o2->llen = k->llen + ll; o2->pb = NEG; o2->pn = NEG; }
                else o2 = &nb[a2];
                o2->pn = lse(o2->pn, ((k->n && k->lab[k->n - 1] == c) ? pb : tt) + v);
            }
        }
        if (nn > beam) {
            for (int i = 0; i < nn; i++) order[i] = i;
            SB = nb; qsort(order, nn, sizeof(int), cmp_idx);
            for (int i = 0; i < beam; i++) tmpb[i] = nb[order[i]];
            memcpy(beams, tmpb, sizeof(Beam) * beam); nbm = beam;
        } else { memcpy(beams, nb, sizeof(Beam) * nn); nbm = nn; }
    }
    int best = -1; double bl = 0;
    for (int i = 0; i < nbm; i++) {              /* the first of the highest (Python: stable sort by -logp, [0]) */
        if (FC ? !fc_member(FC, FC_BOFF, FC_NB, FC_B, FC_NW, cflag, beams[i].low, beams[i].llen) : !member(wb, wo, nw, cflag, beams[i].low, beams[i].llen)) continue;
        double l = tot(&beams[i]);
        if (best < 0 || l > bl) { best = i; bl = l; }
    }
    int n = 0;
    if (best >= 0) { n = beams[best].n; memcpy(out, beams[best].lab, sizeof(int) * n); *out_lp = bl; }
    free(beams); free(nb); free(tmpb); free(order);
    return n;
}

/* ---- front-coded word list: blocks of FB words; entry = varint lcp with the previous word (0 at a block
   head), varint suffix length, suffix bytes; boff[k] = byte offset of block k (nb + 1 entries).  The same sorted list as
   the plain blob, so every prefix / membership answer is identical. */
static long rdv(const unsigned char *s, long *pos) { long v = 0; int sh = 0; unsigned char b; do { b = s[(*pos)++]; v |= (long)(b & 127) << sh; sh += 7; } while (b & 128); return v; }

/* n bytes of src written to out[at..], keeping only what falls inside out[0..FC_BUF) */
static void put(char *out, long at, const unsigned char *src, long n) {
    if (at >= FC_BUF) return;
    if (at + n > FC_BUF) n = FC_BUF - at;
    memcpy(out + at, src, n);
}

/* index of the first word >= p (nw if none); the word's first FC_BUF bytes are written to out (FC_BUF bytes), its full
   length to *ol.  lp <= FC_BUF: every comparison with p reads at most lp bytes of the word. */
static long fc_lower(const unsigned char *fc, const int *boff, long nb, int FB, long nw, const char *p, int lp, char *out, int *ol) {
    long lo = 0, hi = nb - 1, k = 0;
    while (lo <= hi) {                       /* last block whose head <= p */
        long mid = (lo + hi) / 2, pos = boff[mid]; rdv(fc, &pos); long len = rdv(fc, &pos);
        if (cmpb((const char *)fc + pos, (int)len, p, lp) <= 0) { k = mid; lo = mid + 1; } else hi = mid - 1;
    }
    long pos = boff[k]; int cur = 0;
    for (long j = 0; j < FB && k * FB + j < nw; j++) {
        long lcp = rdv(fc, &pos), sl = rdv(fc, &pos);
        put(out, lcp, fc + pos, sl); pos += sl; cur = (int)(lcp + sl);
        if (cmpb(out, cur, p, lp) >= 0) { *ol = cur; return k * FB + j; }
    }
    if (k + 1 < nb) { long q = boff[k + 1]; rdv(fc, &q); long len = rdv(fc, &q); put(out, 0, fc + q, len); *ol = (int)len; return (k + 1) * FB; }
    *ol = 0; return nw;
}

int fc_is_prefix(const unsigned char *fc, const int *boff, long nb, int FB, long nw, const char *p, int lp) {
    if (lp > FC_BUF) return 0;
    char buf[FC_BUF]; int ol; long i = fc_lower(fc, boff, nb, FB, nw, p, lp, buf, &ol);
    return i < nw && ol >= lp && memcmp(buf, p, lp) == 0;
}
int fc_member(const unsigned char *fc, const int *boff, long nb, int FB, long nw, const unsigned char *flags, const char *p, int lp) {
    if (lp > FC_BUF) return 0;
    char buf[FC_BUF]; int ol; long i = fc_lower(fc, boff, nb, FB, nw, p, lp, buf, &ol);
    return i < nw && ol == lp && memcmp(buf, p, lp) == 0 && (flags ? flags[i] != 0 : 1);
}
