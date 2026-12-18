"""Exit certificate for the early-exit L (numpy, used by calibration and the runtime): per line, from part 1's outputs
(ids [T2], blank log P [T2], topv / topi [T2, k] log-probs sorted, blank = id 0 included) over the line's frames:
  sub  = min over decoded runs of  max_t∈run ( lp(c) - best other non-blank lp )
  ins  = min over decoded runs of  max_t∈run ( lp(c) - blank lp )
  dele = min over blank frames not next to a run of ( blank lp - best non-blank lp )
(+inf where there is nothing to check).  A class absent from the top-k counts as -1e4."""
import numpy as np
BIG = 1e4


def certificate(ids, blank, topv, topi, n):
    ids, blank, topv, topi = ids[:n], blank[:n], topv[:n], topi[:n]
    nb = np.where(topi > 0, topv, -BIG)                       # non-blank candidates' log-probs
    best_nb = nb.max(1)
    sub = ins = dele = BIG
    emit = ids > 0
    if emit.any():
        t = np.flatnonzero(emit)
        starts = np.r_[True, (np.diff(t) > 1) | (ids[t][1:] != ids[t][:-1])]
        run_id = np.cumsum(starts) - 1
        c = ids[t]
        lc = np.where(topi[t] == c[:, None], topv[t], -BIG).max(1)            # lp of the emitted class
        other = np.where((topi[t] > 0) & (topi[t] != c[:, None]), topv[t], -BIG).max(1)
        s_m = lc - other; i_m = lc - blank[t]
        sub = float(np.maximum.reduceat(s_m, np.flatnonzero(starts)).min())
        ins = float(np.maximum.reduceat(i_m, np.flatnonzero(starts)).min())
        near = np.zeros(n, bool); near[t] = True
        near[np.clip(t - 1, 0, n - 1)] = True; near[np.clip(t + 1, 0, n - 1)] = True
        far = ~near
    else:
        far = np.ones(n, bool)
    if far.any():
        dele = float((blank[far] - best_nb[far]).min())
    return sub, ins, dele


def collapse(ids, n):
    out, prev = [], 0
    for c in ids[:n]:
        c = int(c)
        if c and c != prev: out.append(c)
        prev = c
    return tuple(out)
