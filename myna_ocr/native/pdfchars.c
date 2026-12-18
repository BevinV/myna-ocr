/* One pass over a pdfium text page: the same FPDFText_* calls, in the same order, that
   pdfpage.read_chars made one ctypes call at a time, written into arrays.  The font-name buffer is one
   256-byte buffer reused across characters, exactly as the Python loop reused its ctypes buffer
   (a name longer than the buffer leaves the previous name in it).  Built by native/build.sh. */
#include <string.h>
typedef void *TP;
typedef struct { float left, top, right, bottom; } RECTF;
typedef struct { float a, b, c, d, e, f; } MATRIX;
extern int FPDFText_CountChars(TP);
extern unsigned int FPDFText_GetUnicode(TP, int);
extern int FPDFText_HasUnicodeMapError(TP, int);
extern int FPDFText_GetCharBox(TP, int, double *, double *, double *, double *);
extern int FPDFText_GetLooseCharBox(TP, int, RECTF *);
extern double FPDFText_GetFontSize(TP, int);
extern int FPDFText_GetMatrix(TP, int, MATRIX *);
extern float FPDFText_GetCharAngle(TP, int);
extern int FPDFText_GetCharOrigin(TP, int, double *, double *);
extern int FPDFText_IsGenerated(TP, int);
extern int FPDFText_GetFontWeight(TP, int);
extern unsigned long FPDFText_GetFontInfo(TP, int, void *, unsigned long, int *);
extern int FPDFText_GetFillColor(TP, int, unsigned int *, unsigned int *, unsigned int *, unsigned int *);

/* per char i (all n): uni, maperr, tok + tb[4] (l, r, b, t as GetCharBox gives), lok + lb[4] (left, bottom,
   right, top), fs, mok + mt[4] (a, b, c, d), ang (only where !mok), ook + org[2], gen, wt, fok + font[256],
   ffl, fillok + fill (rgb) */
void read_all(TP tp, int n, unsigned int *uni, int *maperr, int *tok, double *tb, int *lok, double *lb,
              double *fs, int *mok, double *mt, double *ang, int *ook, double *org, int *gen, int *wt,
              int *fok, char *font, int *ffl, int *fillok, int *fill) {
    char fbuf[256]; memset(fbuf, 0, sizeof fbuf);
    double l, r, b, t, ox, oy; RECTF rc; MATRIX m; int fflag; unsigned int cr, cg, cb, ca;
    for (int i = 0; i < n; i++) {
        uni[i] = FPDFText_GetUnicode(tp, i);
        maperr[i] = FPDFText_HasUnicodeMapError(tp, i);
        tok[i] = FPDFText_GetCharBox(tp, i, &l, &r, &b, &t);
        tb[4 * i] = l; tb[4 * i + 1] = r; tb[4 * i + 2] = b; tb[4 * i + 3] = t;
        lok[i] = FPDFText_GetLooseCharBox(tp, i, &rc);
        lb[4 * i] = rc.left; lb[4 * i + 1] = rc.bottom; lb[4 * i + 2] = rc.right; lb[4 * i + 3] = rc.top;
        fs[i] = FPDFText_GetFontSize(tp, i);
        mok[i] = FPDFText_GetMatrix(tp, i, &m);
        if (mok[i]) { mt[4 * i] = m.a; mt[4 * i + 1] = m.b; mt[4 * i + 2] = m.c; mt[4 * i + 3] = m.d; ang[i] = 0; }
        else ang[i] = FPDFText_GetCharAngle(tp, i);
        ook[i] = FPDFText_GetCharOrigin(tp, i, &ox, &oy);
        org[2 * i] = ox; org[2 * i + 1] = oy;
        gen[i] = FPDFText_IsGenerated(tp, i);
        wt[i] = FPDFText_GetFontWeight(tp, i);
        fflag = 0;
        fok[i] = FPDFText_GetFontInfo(tp, i, fbuf, 256, &fflag) != 0;
        memcpy(font + 256 * (long)i, fbuf, 256);
        ffl[i] = fflag;
        fillok[i] = FPDFText_GetFillColor(tp, i, &cr, &cg, &cb, &ca);
        fill[i] = (int)((cr << 16) | (cg << 8) | cb);
    }
}
