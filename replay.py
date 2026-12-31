"""Replay of single-resident days through the detectors of a target home. The timing of the detectors is read from the anonymous log of the target home; no source is used."""
import numpy as np
from data import *


def candidates(H, homes, n, r, lo=.1, N=L):
    """windows of couples whose two days are overlaid at a random offset and seen by the detectors of the home"""
    W, h = [], []
    while len(W) < n:
        x = homes[r.integers(len(homes))]; D = H.rec[x]; a, b = r.choice(len(D), 2, False); A, B = D[a], D[b]
        if len(A[0]) < 40 or len(B[0]) < 40: continue
        off = A[0][0] - B[0][0] + r.uniform(-5400, 5400); t, s, u, y, o = H.view(x, overlay(A[0], A[1], A[2], B[0] + off, B[1], B[2], HOLD))
        if len(t) <= N + 1: continue
        for _ in range(3):
            i = r.integers(0, len(t) - N); m = y[i:i + N].mean()
            if lo < m < 1 - lo and len(W) < n: W.append((t[i:i + N], s[i:i + N], u[i:i + N], y[i:i + N].astype(np.int64), o[i:i + N])); h.append(x)
    return W, h


def detector_profile(ev, names):
    """read the timing of the target's detectors from its anonymous log: ON time and dead time per sensor kind. A kind whose ON time hardly varies has a fixed pulse, and its shortest gaps show the dead time"""
    P = {}
    for n in names:
        q = [(t, u) for t, s, u in ev if s == n]
        if len(q) < 50: continue
        t, u = np.array(q).T; a, b = np.percentile(u, [25, 75]); fixed = b - a < 2.; P[n] = (float(np.median(u)), float(np.percentile(np.diff(t), 2))) if fixed else (0., 0.)
    return P


def refit(H, h, r, have=None, pulse=(30., 60.), touch=(90., 95.), merge=.8, ptouch=.45, pk=.85):
    """the same days recorded by another installation: one motion detector per room (sometimes two), vibration sensors on some furniture, contacts on doors"""
    S = H.sens[h]; m = np.full(len(S), -1); sens, on, dead = [], [], []; rooms = {}
    near = {5: 3, 7: 6, 8: 2, 9: 6, 4: 1, 6: 3}                # a room type the target home does not have is taken as its usual neighbor: dining as living, entry as hall, laundry as kitchen
    for i, a in enumerate(S):
        k = int(a[0]); k = k if have is None or k in have else near.get(k, k); rooms.setdefault((k, int(a[1]) if k == int(a[0]) else 0), []).append(i)
    def add(k, kind, p): sens.append((k[0], k[1], kind)); on.append(p[0]); dead.append(p[1]); return len(sens) - 1
    for k, v in rooms.items():
        mo = [i for i in v if S[i][2] != 2]; do = [i for i in v if S[i][2] == 2]; tc = [i for i in mo if S[i][2] == 0 and k[0] in (1, 2, 3, 4, 5) and len(mo) > 1 and r.random() < ptouch]; mo = [i for i in mo if i not in tc]
        if mo and r.random() < merge: m[mo] = add(k, 0, pulse)
        elif mo: c = r.integers(0, 2, len(mo)); a = add(k, 0, pulse); b = add(k, 0, pulse) if c.any() and not c.all() else a; m[mo] = np.where(c == 0, a, b)
        for i in tc: m[i] = add(k, 0, touch)
        for i in do:
            if r.random() < pk: m[i] = add(k, 2, (0., 0.))
    out = []
    for t, s, u in H.rec[h]:
        q = m[s]; k = q >= 0; d = debounce((t[k], q[k], u[k]), HOLD)
        if len(d[0]) >= 60: out.append(d)
    return out, np.array(sens, np.int16), np.array(on), np.array(dead)


def refitted(H, homes, K, seed=0, n=8, **k):
    r = np.random.default_rng(seed); rec, sens, det = {}, {}, {}
    for h in homes:
        for j in range(K):
            d, s, on, de = refit(H, h, r, **k)
            if len(d) >= 6 and len(s) >= 5: rec[f'{h}#{j}'] = d; sens[f'{h}#{j}'] = s; det[f'{h}#{j}'] = (np.r_[on, np.zeros(64 - len(on))], np.r_[de, np.zeros(64 - len(de))])
    G = Homes(rec, sens); G.det = det
    for h in rec: G.rhythm(h, np.random.default_rng([seed, sum(map(ord, h))]), n)
    return G
