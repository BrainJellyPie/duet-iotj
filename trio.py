"""Three residents. State after event t: the last events p >= q of the two other residents (0 = has not appeared). O(N^3) time, still exact.
usage: trio.py check           comparison with the sum over all splits of short logs
       trio.py fold steps      trains with three overlaid days and scores the ten homes of the fold"""
import sys, json, time, itertools
import numpy as np, numba as nb, torch
import chains as C
INF = 1e18


@nb.njit(cache=True)
def _add(a, b):
    if a < b: a, b = b, a
    return a if b <= -INF / 2 else a + np.log1p(np.exp(b - a))


@nb.njit(cache=True)
def forward3(s, b, e, e0):
    """A[t][p, q] with p >= q; p = q only when both are 0. e0[0], e0[1] = scores for one / two residents never seen"""
    N = s.shape[0]; A = np.full((N, N, N), -INF); A[0, 0, 0] = 0.
    for t in range(N - 1):
        j = t + 1; x = s[t, j]
        for p in range(t + 1):
            for q in range(p + 1):
                a = A[t, p, q]
                if a <= -INF / 2: continue
                A[j, p, q] = _add(A[j, p, q], a + x)                       # the active resident goes on
                if p == 0: A[j, j, 0] = _add(A[j, j, 0], a + b[j]); continue
                A[j, j, q] = _add(A[j, j, q], a + s[p - 1, j])             # the one seen more recently resumes
                A[j, j, p] = _add(A[j, j, p], a + (b[j] if q == 0 else s[q - 1, j]))
    Z = -INF
    for p in range(N):
        for q in range(p + 1):
            if A[N - 1, p, q] > -INF / 2: Z = _add(Z, A[N - 1, p, q] + _end(p, q, e, e0, N))
    return A, Z


@nb.njit(cache=True)
def _end(p, q, e, e0, N):
    z = e[N - 1]
    if p == 0: return z + e0[0]
    z += e[p - 1]
    return z + (e0[1] if q == 0 else e[q - 1])


@nb.njit(cache=True)
def marginals3(s, b, e, e0):
    N = s.shape[0]; A, Z = forward3(s, b, e, e0); M = np.zeros((N, N)); mb = np.zeros(N); me = np.zeros(N); m0 = np.zeros(2); B = np.full((N, N), -INF)
    for p in range(N):
        for q in range(p + 1):
            if A[N - 1, p, q] <= -INF / 2: continue
            B[p, q] = _end(p, q, e, e0, N); w = np.exp(A[N - 1, p, q] + B[p, q] - Z); me[N - 1] += w
            if p == 0: m0[0] += w
            else:
                me[p - 1] += w
                if q == 0: m0[1] += w
                else: me[q - 1] += w
    for t in range(N - 2, -1, -1):
        j = t + 1; x = s[t, j]; B2 = np.full((N, N), -INF)
        for p in range(t + 1):
            for q in range(p + 1):
                a = A[t, p, q]
                if a <= -INF / 2: continue
                v = x + B[p, q]; M[t, j] += np.exp(a + v - Z)
                if p == 0: u = b[j] + B[j, 0]; mb[j] += np.exp(a + u - Z); v = _add(v, u)
                else:
                    u = s[p - 1, j] + B[j, q]; M[p - 1, j] += np.exp(a + u - Z); v = _add(v, u)
                    if q == 0: u = b[j] + B[j, p]; mb[j] += np.exp(a + u - Z)
                    else: u = s[q - 1, j] + B[j, p]; M[q - 1, j] += np.exp(a + u - Z)
                    v = _add(v, u)
                B2[p, q] = v
        B = B2
    return Z, M, mb, me, m0


@nb.njit(cache=True)
def sample3(s, b, e, e0, n, seed):
    """n = 0: the best split (max-product on the same lattice) is found by the caller with a sharpened score"""
    np.random.seed(seed); N = s.shape[0]; A, Z = forward3(s, b, e, e0); Y = np.zeros((n, N), np.int8)
    for r in range(n):
        u = np.random.random(); c = 0.; P = Q = 0; done = False
        for p in range(N):
            for q in range(p + 1):
                if A[N - 1, p, q] > -INF / 2:
                    c += np.exp(A[N - 1, p, q] + _end(p, q, e, e0, N) - Z); P = p; Q = q
                    if u < c: done = True; break
            if done: break
        cur = 0; op = 1; oq = 2                                            # names of the active chain and of the chains ending at P and Q
        for j in range(N - 1, 0, -1):
            Y[r, j] = cur; t = j - 1
            if P != j: continue                                            # event t belongs to the same chain
            # event t was active, the chain of j resumed: previous state = {x, Q} where x is the last event of the chain of j
            w = np.full(j + 1, -INF)
            for x in range(j):
                a, c_ = (x, Q) if x >= Q else (Q, x)
                if a == c_ and a != 0: continue
                if A[t, a, c_] > -INF / 2: w[x] = A[t, a, c_] + (b[j] if x == 0 else s[x - 1, j])
            m = w.max(); z = 0.
            for x in range(j): z += np.exp(w[x] - m)
            u = np.random.random() * z; c = 0.; X = 0
            for x in range(j):
                c += np.exp(w[x] - m); X = x
                if u < c: break
            # the chain that was cur now ends at X; the active chain at t is the one named op
            nc = op; a, na, c_, nq = (X, cur, Q, oq)
            if a >= c_: P, op, Q, oq = a, na, c_, nq
            else: P, op, Q, oq = c_, nq, a, na
            cur = nc
        Y[r, 0] = cur
    return Y


@nb.njit(cache=True)
def gold3(y):
    N = len(y); G = np.zeros((N, N)); gb = np.zeros(N); ge = np.zeros(N); g0 = np.zeros(2); l = np.array([-1, -1, -1])
    for j in range(N):
        v = y[j]
        if l[v] >= 0: G[l[v], j] = 1.
        elif j > 0: gb[j] = 1.
        l[v] = j
    k = 0
    for v in range(3):
        if l[v] >= 0: ge[l[v]] = 1.; k += 1
    if k == 1: g0[0] = 1.
    if k == 2: g0[1] = 1.
    return G, gb, ge, g0


class LogZ3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, b, e, e0):
        S, B, E, E0 = [x.detach().double().numpy() for x in (s, b, e, e0)]; R = [marginals3(S[i], B[i], E[i], E0[i]) for i in range(len(B))]; ctx.save_for_backward(*[torch.from_numpy(np.stack([r[k] for r in R])).to(s.dtype) for k in (1, 2, 3, 4)]); return torch.tensor([r[0] for r in R], dtype=s.dtype)
    @staticmethod
    def backward(ctx, g): M, mb, me, m0 = ctx.saved_tensors; return g[:, None, None] * M, g[:, None] * mb, g[:, None] * me, g[:, None] * m0


def nll3(s, b, e, e0, Y):
    G = [gold3(y) for y in Y]; g, gb, ge, g0 = [torch.from_numpy(np.stack([x[k] for x in G])).to(s.dtype) for k in range(4)]; return LogZ3.apply(s, b, e, e0) - ((torch.where(g > 0, s, torch.zeros_like(s))).sum((1, 2)) + (b * gb).sum(1) + (e * ge).sum(1) + (e0 * g0).sum(1))


def ari3(p, y):
    k = max(p.max(), y.max()) + 1; T = np.zeros((k, k)); np.add.at(T, (p, y), 1); c = lambda v: (v * (v - 1) / 2).sum(); n = len(y); a, b = c(T.sum(1)), c(T.sum(0)); e = a * b / (n * (n - 1) / 2); m = (a + b) / 2; return (c(T) - e) / (m - e) if m - e > 1e-9 else 0.


def medoid(Y):
    """the sampled split with the largest mean adjusted Rand index to the other samples"""
    n, N = Y.shape; O = np.stack([Y == k for k in range(3)]).astype(float); ov = sum(((O[a] @ O[b].T) ** 2) for a in range(3) for b in range(3)); s = (ov - N) / 2; c = (O.sum(2) ** 2).sum(0); r = (c - N) / 2; T = N * (N - 1) / 2; e = r[:, None] * r[None] / T; m = (r[:, None] + r[None]) / 2; return Y[((s - e) / np.maximum(m - e, 1e-9)).mean(1).argmax()].astype(np.int64)


def check():
    r = np.random.default_rng(0); N = 8
    for rep in range(3):
        s = r.normal(size=(N, N)) * 1.5; b = r.normal(size=N); e = r.normal(size=N); e0 = r.normal(size=2); Y = []
        for q in itertools.product(range(3), repeat=N - 1):
            y = (0,) + q; seen = [0]; ok = True
            for v in q:
                if v not in seen:
                    if v != len(seen): ok = False; break
                    seen.append(v)
            if ok: Y.append(y)
        V = [];
        for y in Y: G, gb, ge, g0 = gold3(np.array(y)); V.append((G * s).sum() + (gb * b).sum() + (ge * e).sum() + (g0 * e0).sum())
        V = np.array(V); Z0 = np.logaddexp.reduce(V); p = np.exp(V - Z0); Z, M, mb, me, m0 = marginals3(s, b, e, e0); Mb = sum(q * gold3(np.array(y))[0] for q, y in zip(p, Y)); meb = sum(q * gold3(np.array(y))[2] for q, y in zip(p, Y)); m0b = sum(q * gold3(np.array(y))[3] for q, y in zip(p, Y))
        S = sample3(s, b, e, e0, 60000, rep)
        def canon(y):
            m = {}; return tuple(m.setdefault(int(v), len(m)) for v in y)
        import collections; cnt = collections.Counter(map(canon, S)); gap = max(abs(cnt[y] / 60000 - q) for y, q in zip(Y, p))
        print('splits', len(Y), 'log Z %.8f %.8f | marginal gap %.1e end %.1e none %.1e | sampling gap %.4f' % (Z, Z0, abs(M - Mb).max(), abs(me - meb).max(), abs(m0 - m0b).max(), gap)); assert abs(Z - Z0) < 1e-8 and abs(M - Mb).max() < 1e-8 and gap < .01


def trio(H, h, r, n=128, shift=5400.):
    from data import overlay, HOLD
    for _ in range(300):
        D = H.rec[h]; i = r.choice(len(D), 3, False); A, B, E = [D[k] for k in i]; q1, q2 = r.uniform(-shift, shift, 2); t, s, u, y, _ = overlay(A[0], A[1], A[2], B[0] + q1, B[1], B[2], HOLD)
        # the third day is overlaid on the couple; sources 0/1 come from the first overlay
        t2, s2, u2, y2, _ = overlay(t, s, u, E[0] + q2, E[1], E[2], HOLD); ix = {(a, b): c for a, b, c in zip(t, s, y)}; lab = np.array([2 if w else ix[(a, b)] for a, b, w in zip(t2, s2, y2)])
        if len(t2) <= n + 1: continue
        k = r.integers(0, len(t2) - n); m = np.bincount(lab[k:k + n], minlength=3) / n
        if m.min() > .1: return t2[k:k + n], s2[k:k + n], u2[k:k + n], lab[k:k + n].astype(np.int64), np.zeros(n, np.int16)
    return None


if __name__ == '__main__':
    if sys.argv[1] == 'check': check(); sys.exit()
    from lab import *
    import models as M, classic as K
    fold, steps = int(sys.argv[1]), int(sys.argv[2]); OUT = CACHE + 'trio/'; os.makedirs(OUT, exist_ok=True); H = load_homes(); d, F_ = split_homes(H.names); te = F_[fold]; tr = d + [h for i, f in enumerate(F_) if i != fold for h in f]; T = tables(H, H.names); TB = K.solo_table(H, tr); CFG = setting('classic_cfg.json'); LR = setting('lr.json')
    def mk(hs, n, r):
        W, h = [], []
        while len(W) < n:
            x = hs[r.integers(len(hs))]; w = trio(H, x, r)
            if w is not None: W.append(w); h.append(T.ix[x])
        return pack(W, h)
    t0 = time.time(); V = mk(te, 160, np.random.default_rng(31 + fold)); P = mk(tr, steps * 16, np.random.default_rng(41 + fold)); print('pool %.0fs' % (time.time() - t0), 'shares', np.sort(np.stack([np.bincount(y, minlength=3) for y in V['y']]), 1).mean(0) / L, flush=True)
    class Duet3(M.Duet):
        def __init__(s): super().__init__(); s.h1.e0 = nn.Linear(M.D0, 2)
        def scores(s, f):
            h = s.ctx(f); k = s.h1; e0 = k.e0(h.mean(1)); S, b, e, _ = k(h, f); return S, b, e, e0
        def loss(s, f, it=0): return nll3(*s.scores(f), f['y']).mean() / L
        def split(s, f): S, b, e, e0 = [x.detach().double().numpy() for x in s.scores(f)]; return np.stack([medoid(sample3(S[i], b[i], e[i], e0[i], 300, i)) for i in range(len(b))])
    class DPCL3(M.DPCL):
        def loss(s, f, it=0): v = F.normalize(s(f), dim=-1); y = F.one_hot(torch.from_numpy(f['y']), 3).float(); return ((v @ v.transpose(1, 2) - y @ y.transpose(1, 2)) ** 2).mean()
        def split(s, f): from sklearn.cluster import KMeans; return np.stack([KMeans(3, n_init=4, random_state=0).fit_predict(z) for z in F.normalize(s(f), dim=-1).numpy()]).astype(np.int64)
    import torch.nn.functional as F
    O = {'y': V['y'], 'h': V['h']}
    f = feats(V, T); S = torch.from_numpy(K.table_scores(f, TB, CFG['f_rh'], CFG['f_lag'])).numpy(); O['Factorial semi-Markov'] = np.stack([medoid(sample3(S[i] * 6., np.full(L, CFG['f_b0'] * 6.), np.zeros(L), np.zeros(2), 60, i)) for i in range(len(S))])      # the scores are multiplied by 6, so that the draws gather on the most probable split; O['One resident'] = V['y'] * 0
    print('Factorial semi-Markov %.4f' % np.mean([ari3(p, y) for p, y in zip(O['Factorial semi-Markov'], V['y'])]), flush=True)
    for n, net in (('Deep clustering', DPCL3()), ('Duet', Duet3())):
        torch.manual_seed(0); t0 = time.time(); fit(net, P, T, steps, lr=LR.get(n, 2e-3)); O[n] = predict(net.split, V, T, pairs=getattr(net, 'pairs', True)); print('%-22s %.4f %.0fs' % (n, np.mean([ari3(p, y) for p, y in zip(O[n], V['y'])]), time.time() - t0), flush=True); np.savez_compressed(OUT + f'trio_{fold}.npz', **O)
