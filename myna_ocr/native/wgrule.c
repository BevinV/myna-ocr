/* wordgraph.rule_edges' counts in C (11-30 night): for every slot (i, nb[i, k]), the horizontal rules whose middle y lies
   strictly between the two words' centre ys and that span both centres in x (rule x0 <= min cx + 0.3, x1 >= max cx - 0.3),
   and the vertical rules likewise with x / y swapped -- all in float32 as the NumPy code (a + 0.3 rounds to float32).
   cnt[i, k, 0 / 1] = the counts (as float); the caller divides by 3 and clips.  Built with -ffp-contract=off. */
#include <stdint.h>

static float mn(float a, float b) { return a < b ? a : b; }
static float mx(float a, float b) { return a > b ? a : b; }

void rule_edges_c(const float *cx, const float *cy, long n, const int64_t *nb, long K, const float *hr, long mh,
                  const float *vr, long mv, float *cnt) {
    for (long i = 0; i < n; i++)
        for (long k = 0; k < K; k++) {
            long j = (long)nb[i * K + k];
            float xa = mn(cx[i], cx[j]), xb = mx(cx[i], cx[j]), ya = mn(cy[i], cy[j]), yb = mx(cy[i], cy[j]);
            float xa3 = xa + 0.3f, xb3 = xb - 0.3f, ya3 = ya + 0.3f, yb3 = yb - 0.3f;
            int ch = 0, cv = 0;
            for (long r = 0; r < mh; r++) {   /* horizontal: position across = y, span along = x */
                const float *q = hr + 4 * r; float pos = (q[1] + q[3]) / 2.0f;
                ch += (pos > ya) & (pos < yb) & (q[0] <= xa3) & (q[2] >= xb3);
            }
            for (long r = 0; r < mv; r++) {   /* vertical: position across = x, span along = y */
                const float *q = vr + 4 * r; float pos = (q[0] + q[2]) / 2.0f;
                cv += (pos > xa) & (pos < xb) & (q[1] <= ya3) & (q[3] >= yb3);
            }
            cnt[(i * K + k) * 2] = (float)ch; cnt[(i * K + k) * 2 + 1] = (float)cv;
        }
}
