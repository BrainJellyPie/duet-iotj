"""The protocol of arXiv 2611.06296 for the 26 sessions: windows of w consecutive events slide by one, names are given by the order of first appearance in each window, and an event counts when its set of residents is exactly right.
Also the scores of the article: best naming inside the window, events of both residents left out."""
import numpy as np


def first_names(seq):
    """seq of label sets (tuples); returns tuples renamed by order of first appearance"""
    m = {}; o = []
    for q in seq:
        for v in q:
            if v not in m: m[v] = len(m)
        o.append(tuple(sorted(m[v] for v in q)))
    return o


def tosets(y): return [(0, 1) if v == 2 else (int(v),) for v in y]


def protocol(p, y, w=16, seg=30):
    """p: predicted 0/1 per raw event, y: 0, 1, 2 (= both). returns Acc, CRL, RCE"""
    P, Y = tosets(p), tosets(y); A, R = [], []
    for i in range(len(p) - w + 1):
        a, b = first_names(P[i:i + w]), first_names(Y[i:i + w]); ok = [u == v for u, v in zip(a, b)]; A.append(np.mean(ok))
        for v in {x for q in b for x in q}:                      # run of correct events of this resident before the first error
            r = 0
            for u, z in zip(b, ok):
                if v in u:
                    if not z: break
                    r += 1
            R.append(r)
    C = [abs(len({x for q in P[i:i + seg] for x in q}) - len({x for q in Y[i:i + seg] for x in q})) for i in range(0, max(len(p) - seg + 1, 1), seg)]
    return np.mean(A), np.mean(R), np.mean(C)


def local(p, y, w=16, how='acc'):
    """windows of w events that contain both residents: best-naming accuracy, balanced accuracy and adjusted Rand index over events with a single source"""
    from lab import ari, acc, bal
    O = []
    for i in range(len(p) - w + 1):
        b = y[i:i + w]; k = (b == 0) | (b == 1); q = b[k]
        if k.sum() < w // 2 or q.min() == q.max(): continue
        a = p[i:i + w][k]; O.append((acc(a, q), bal(a, q), ari(a, q)))
    return np.mean(O, 0) if O else np.full(3, np.nan)
