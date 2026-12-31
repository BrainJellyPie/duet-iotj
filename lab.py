"""Scores, training loop, and test windows"""
import time, numpy as np, torch, torch.nn as nn
from data import *
import models as M
torch.set_num_threads(1)


def ari(p, y):
    """adjusted Rand index of one window; labels below 0 are not scored"""
    k = y >= 0; p, y = p[k], y[k]; n = len(y)
    if n < 2: return np.nan
    C = np.array([[((p == a) & (y == b)).sum() for b in (0, 1)] for a in (0, 1)], float); c = lambda v: (v * (v - 1) / 2).sum(); a, b = c(C.sum(1)), c(C.sum(0)); e = a * b / (n * (n - 1) / 2); m = (a + b) / 2; return (c(C) - e) / (m - e) if abs(m - e) > 1e-9 else 0.


def acc(p, y): k = y >= 0; a = (p[k] == y[k]).mean(); return max(a, 1 - a)
def linkset(z): return {(int(a), int(b)) for v in (0, 1) for a, b in zip(np.where(z == v)[0][:-1], np.where(z == v)[0][1:])}
def linkf1(p, y): A, B = linkset(p), linkset(y); return 2 * len(A & B) / max(len(A) + len(B), 1)
def bal(p, y):
    """balanced accuracy after the two residents have been matched to the truth"""
    k = y >= 0; p, y = p[k], y[k]; f = lambda q: np.mean([(q[y == v] == v).mean() for v in (0, 1) if (y == v).any()]); return max(f(p), f(1 - p))
def score(P, Y): return np.array([[ari(p, y), acc(p, y), bal(p, y), linkf1(p, y)] for p, y in zip(P, Y)])


def testset(H, homes, n, seed, **k):
    """n windows for every home; the same windows for all methods"""
    W, h = [], []
    for i, x in enumerate(homes):
        r = np.random.default_rng([seed, i, sum(map(ord, x))]); g = 0
        while g < n:
            w = H.window(x, r, **k)
            if w is None: break
            W.append(w); h.append(x); g += 1
    return W, h


def tables(H, homes, prior=None):
    R = {h: H.rhythm(h, np.random.default_rng([5, sum(map(ord, h))])) for h in homes}; return Table(homes, {h: H.sens[h] for h in homes}, R, None if prior is None else torch.from_numpy(prior).float())


def pool(H, homes, n, seed, T, **k):
    r = np.random.default_rng(seed); W, h = [], []
    while len(W) < n:
        x = homes[r.integers(len(homes))]; w = H.window(x, r, **k)
        if w is not None: W.append(w); h.append(T.ix[x])
    return pack(W, h)


def fit(net, P, T, steps, bs=16, lr=2e-3, wd=1e-3, seed=0, log=0, tag=''):
    torch.manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.15); n = len(P['h']); net.train(); t0 = time.time(); a = 0.
    for it in range(steps):
        i = np.arange(it * bs, (it + 1) * bs) % n; l = net.loss(feats(P, T, i, getattr(net, 'pairs', True)), it); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); a = .98 * a + .02 * l.item()
        if log and (it + 1) % log == 0: print(f'   {tag} {it + 1} loss {a / (1 - .98 ** (it + 1)):.4f} {time.time() - t0:.0f}s', flush=True)
    return net.eval()


@torch.no_grad()
def predict(f, B, T, bs=50, pairs=True):
    n = len(B['h']); return np.concatenate([f(feats(B, T, np.arange(i, min(i + bs, n)), pairs)) for i in range(0, n, bs)])
