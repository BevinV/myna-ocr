/* textlines.words' word-boundary loop in C (2026-11-30): the same tests in the same order, float32 box arithmetic as NumPy 2 scalars
   (NEP 50: float32 op Python float stays float32 where the Python code mixes them; the 0.5 / WORD_GAP products are compared exactly as
   the Python code does), built with -ffp-contract=off.  Per character (precomputed in Python): space, false (artefact) space, break
   (not kept / CR LF / space / control or format char), quarter, RTL, Brahmic, mark; F = the loose box in its own quarter's frame; size.
   wid[i] = the word character i joined (words numbered in flush order), -1 when it joined none.  Returns the word count. */
#include <math.h>

static float minf(float a, float b) { return b < a ? b : a; }   /* Python min(a, b): a unless b < a */
static float maxf(float a, float b) { return b > a ? b : a; }   /* Python max(a, b): a unless b > a */

int tl_words(int n, const unsigned char *sp, const unsigned char *fsp, const unsigned char *brk, const int *q,
             const unsigned char *rtl, const unsigned char *brah, const unsigned char *mark, const float *F, const double *size,
             double line_overlap, double word_gap, int *wid) {
    int cur = 0, last = -1, nw = 0, glue = 0;
    for (int i = 0; i < n; i++) wid[i] = -1;
    for (int i = 0; i < n; i++) {
        if (sp[i] && fsp[i]) { glue = cur > 0; continue; }
        if (brk[i]) { if (cur) { nw++; cur = 0; } continue; }
        if (q[i] < 0) { if (cur) { nw++; cur = 0; } continue; }
        if (cur) {
            int j = last;
            if (q[j] != q[i]) { nw++; cur = 0; }
            else {
                const float *a = F + 4 * j, *b = F + 4 * i;
                float hm = minf(a[3] - a[1], b[3] - b[1]);
                /* h = max(hm, 1e-3): a float32 (then LINE_OVERLAP * h is a float32 product) or the Python float 1e-3 (then the
                   product is a Python float, which NumPy 2 casts to float32 to compare with a float32) */
                float lim = (1e-3 > (double)hm) ? (float)(line_overlap * 1e-3) : (float)line_overlap * hm;
                float ovf = minf(a[3], b[3]) - maxf(a[1], b[1]);
                double sz = size[i]; if (size[j] > sz) sz = size[j]; if (1e-3 > sz) sz = 1e-3;   /* max(size_i, size_j, 1e-3) */
                float limg = (float)(word_gap * sz);   /* a Python float compared with a float32: cast to float32 */
                float gapf; int back;
                if (rtl[j] || rtl[i]) { gapf = a[0] - b[2]; back = b[0] > a[2]; }
                else { gapf = b[0] - a[2]; back = b[2] < a[0]; }
                if (back && brah[i] && brah[j] && (mark[i] || mark[j])) back = 0;
                if (glue && ovf >= lim) { }
                else if (ovf < lim || gapf > limg || back) { nw++; cur = 0; }
            }
        }
        glue = 0;
        wid[i] = nw; cur++; last = i;
    }
    if (cur) nw++;
    return nw;
}
