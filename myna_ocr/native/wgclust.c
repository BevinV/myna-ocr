/* wordgraph.graph_clusters in C, identical results (2026-11-25).  Python's insertion-ordered dicts are kept as
   insertion-ordered adjacency lists with dead marks (a key deleted and set again goes to the end, as in a dict), so
   every float sum adds in the same order; the heap pops by (-mean, a, b), a total order, as Python's tuples.
   Inputs: n nodes, E edges (a, b, sum, count) in the pairs dict's order, thr.  Outputs: nodes listed group by group
   (groups by key ascending, members in merge order) and each group's size; returns the number of groups (-1: no memory). */
#include <stdlib.h>
#include <math.h>
typedef struct { int y; double s; long c; int dead; } Ent;
typedef struct { Ent *e; int n, cap; } Adj;
typedef struct { double m; int a, b; } H;

static int find(Adj *A, int y) { for (int i = 0; i < A->n; i++) if (!A->e[i].dead && A->e[i].y == y) return i; return -1; }
static Ent *setdef(Adj *A, int y) {
    int i = find(A, y);
    if (i >= 0) return &A->e[i];
    if (A->n == A->cap) { int nc = A->cap ? 2 * A->cap : 8; Ent *p = realloc(A->e, nc * sizeof(Ent)); if (!p) return NULL; A->e = p; A->cap = nc; }
    A->e[A->n] = (Ent){y, 0.0, 0, 0}; return &A->e[A->n++];
}
static int less(H x, H y) { return x.m < y.m || (x.m == y.m && (x.a < y.a || (x.a == y.a && x.b < y.b))); }
typedef struct { H *v; long n, cap; } Heap;
static int push(Heap *h, H x) {
    if (h->n == h->cap) { long nc = h->cap ? 2 * h->cap : 64; H *p = realloc(h->v, nc * sizeof(H)); if (!p) return -1; h->v = p; h->cap = nc; }
    long i = h->n++; h->v[i] = x;
    while (i > 0) { long p = (i - 1) / 2; if (!less(h->v[i], h->v[p])) break; H t = h->v[i]; h->v[i] = h->v[p]; h->v[p] = t; i = p; }
    return 0;
}
static H pop(Heap *h) {
    H top = h->v[0]; h->v[0] = h->v[--h->n]; long i = 0;
    for (;;) { long l = 2 * i + 1, r = l + 1, m = i;
        if (l < h->n && less(h->v[l], h->v[m])) m = l;
        if (r < h->n && less(h->v[r], h->v[m])) m = r;
        if (m == i) break;
        H t = h->v[i]; h->v[i] = h->v[m]; h->v[m] = t; i = m; }
    return top;
}

int graph_clusters(int n, int E, const int *ea, const int *eb, const double *es, const long *ec, double thr,
                   int *out_nodes, int *out_sizes) {
    Adj *adj = calloc(n > 0 ? n : 1, sizeof(Adj));
    int *alive = malloc((n > 0 ? n : 1) * sizeof(int)), *nxt = malloc((n > 0 ? n : 1) * sizeof(int)), *tail = malloc((n > 0 ? n : 1) * sizeof(int));
    Heap h = {0};
    int ret = -1;
    if (!adj || !alive || !nxt || !tail) goto done;
    for (int i = 0; i < n; i++) { alive[i] = 1; nxt[i] = -1; tail[i] = i; }
    for (int k = 0; k < E; k++) {
        int a = ea[k], b = eb[k];
        if (a == b) continue;
        Ent *e1 = setdef(&adj[a], b); if (!e1) goto done; e1->s += es[k]; e1->c += ec[k];
        Ent *e2 = setdef(&adj[b], a); if (!e2) goto done; e2->s += es[k]; e2->c += ec[k];
    }
    for (int a = 0; a < n; a++)
        for (int i = 0; i < adj[a].n; i++) {
            Ent *e = &adj[a].e[i];
            if (!e->dead && a < e->y && push(&h, (H){-e->s / (double)e->c, a, e->y}) < 0) goto done;
        }
    while (h.n > 0) {
        H t = pop(&h); int a = t.a, b = t.b;
        if (!alive[a] || !alive[b]) continue;
        int ib = find(&adj[a], b);
        if (ib < 0) continue;
        Ent *e = &adj[a].e[ib];
        if (fabs(-t.m - e->s / (double)e->c) > 1e-9) continue;
        if (-t.m <= thr) break;
        nxt[tail[a]] = b; tail[a] = tail[b]; alive[b] = 0;      /* groups[a] += groups.pop(b) */
        Adj B = adj[b]; adj[b] = (Adj){0};
        for (int i = 0; i < B.n; i++) {
            if (B.e[i].dead) continue;
            int y = B.e[i].y; double s = B.e[i].s; long c = B.e[i].c;
            if (y == a) continue;
            int iy = find(&adj[y], b); if (iy >= 0) adj[y].e[iy].dead = 1;
            Ent *x1 = setdef(&adj[a], y); if (!x1) { free(B.e); goto done; } x1->s += s; x1->c += c;
            Ent *x2 = setdef(&adj[y], a); if (!x2) { free(B.e); goto done; } x2->s += s; x2->c += c;
        }
        free(B.e);
        int ia = find(&adj[a], b); if (ia >= 0) adj[a].e[ia].dead = 1;
        for (int i = 0; i < adj[a].n; i++) {
            Ent *x = &adj[a].e[i];
            if (x->dead) continue;
            int y = x->y;
            if (push(&h, (H){-x->s / (double)x->c, a < y ? a : y, a < y ? y : a}) < 0) goto done;
        }
    }
    int k = 0, g = 0;
    for (int a = 0; a < n; a++) {
        if (!alive[a]) continue;
        int sz = 0;
        for (int v = a; v >= 0; v = nxt[v]) { out_nodes[k++] = v; sz++; }
        out_sizes[g++] = sz;
    }
    ret = g;
done:
    if (adj) { for (int i = 0; i < n; i++) free(adj[i].e); free(adj); }
    free(alive); free(nxt); free(tail); free(h.v);
    return ret;
}
