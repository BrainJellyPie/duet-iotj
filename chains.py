"""Exact inference over all ways to split a stream of N anonymous events into two chains.
Event 0 opens the first chain. State after event t: (t is the newest event of the active chain, k is the newest event of the other chain or 0 = not seen yet).
s[i,j]  score that j is the next event of whoever caused i        (i < j)
b[j]    score that j is the first event of the second resident
e[i]    score that i is the last event of its resident;  e0 score of a window with one resident only
Everything is O(N^2) in time. Written in numba; torch sees one autograd function whose gradient is the exact link marginals.
"""
import numpy as np, numba as nb, torch
INF = 1e18


@nb.njit(cache=True, fastmath=False)
def _lse(v, n):
    m = -INF
    for i in range(n):
        if v[i] > m: m = v[i]
    if m <= -INF / 2: return -INF
    z = 0.
    for i in range(n): z += np.exp(v[i] - m)
    return m + np.log(z)


@nb.njit(cache=True)
def forward(s, b, e, e0):
    N = s.shape[0]; A = np.full((N, N), -INF); A[0, 0] = 0.; w = np.empty(N + 1)      # A[t, k], k = 0 none, k = i+1
    for t in range(N - 1):
        j = t + 1
        for k in range(t + 1):
            A[j, k] = A[t, k] + s[t, j]; w[k] = A[t, k] + (b[j] if k == 0 else s[k - 1, j])
        A[j, j] = _lse(w, t + 1)
    for k in range(N): w[k] = A[N - 1, k] + e[N - 1] + (e0 if k == 0 else e[k - 1])
    return A, _lse(w, N)


@nb.njit(cache=True)
def backward(s, b, e, e0):
    N = s.shape[0]; B = np.full((N, N), -INF)
    for k in range(N): B[N - 1, k] = e[N - 1] + (e0 if k == 0 else e[k - 1])
    for t in range(N - 2, -1, -1):
        j = t + 1; r = B[j, j]
        for k in range(t + 1):
            x = s[t, j] + B[j, k]; y = (b[j] if k == 0 else s[k - 1, j]) + r; m = max(x, y); B[t, k] = m + np.log(np.exp(x - m) + np.exp(y - m))
    return B


@nb.njit(cache=True)
def marginals(s, b, e, e0):
    """log Z and the probability of every link, start and end"""
    N = s.shape[0]; A, Z = forward(s, b, e, e0); B = backward(s, b, e, e0); M = np.zeros((N, N)); mb = np.zeros(N); me = np.zeros(N); m0 = 0.
    for t in range(N - 1):
        j = t + 1; stay = 0.
        for k in range(t + 1):
            stay += np.exp(A[t, k] + s[t, j] + B[j, k] - Z); p = np.exp(A[t, k] + (b[j] if k == 0 else s[k - 1, j]) + B[j, j] - Z)
            if k == 0: mb[j] += p
            else: M[k - 1, j] += p
        M[t, j] += stay
    me[N - 1] += 1.
    for k in range(N):
        p = np.exp(A[N - 1, k] + B[N - 1, k] - Z)
        if k == 0: m0 += p
        else: me[k - 1] += p
    return Z, M, mb, me, m0


@nb.njit(cache=True)
def viterbi(s, b, e, e0):
    N = s.shape[0]; a = np.full(N, -INF); a[0] = 0.; bp = np.zeros(N, np.int64)
    for t in range(N - 1):
        j = t + 1; m = -INF; q = 0
        for k in range(t + 1):
            v = a[k] + (b[j] if k == 0 else s[k - 1, j])
            if v > m: m = v; q = k
            a[k] += s[t, j]
        a[j] = m; bp[j] = q
    m = -INF; o = 0
    for k in range(N):
        v = a[k] + (e0 if k == 0 else e[k - 1])
        if v > m: m = v; o = k
    y = np.zeros(N, np.int64); cur = 0
    for t in range(N - 1, 0, -1):
        y[t] = cur
        if o == t: o = bp[t]; cur = 1 - cur
    y[0] = cur
    return m + e[N - 1], y


@nb.njit(cache=True)
def sample(s, b, e, e0, n, seed):
    np.random.seed(seed); N = s.shape[0]; A, Z = forward(s, b, e, e0); Y = np.zeros((n, N), np.int8); w = np.empty(N + 1)
    for r in range(n):
        for k in range(N): w[k] = A[N - 1, k] + e[N - 1] + (e0 if k == 0 else e[k - 1])
        o = _draw(w, N); cur = 0
        for t in range(N - 1, 0, -1):
            Y[r, t] = cur
            if o == t:
                for k in range(t): w[k] = A[t - 1, k] + (b[t] if k == 0 else s[k - 1, t])
                o = _draw(w, t); cur = 1 - cur
        Y[r, 0] = cur
        if Y[r, 0] == 1:
            for t in range(N): Y[r, t] = 1 - Y[r, t]
    return Y


@nb.njit(cache=True)
def _draw(w, n):
    Z = _lse(w, n); u = np.random.random(); c = 0.
    for k in range(n):
        c += np.exp(w[k] - Z)
        if u < c: return k
    return n - 1


@nb.njit(cache=True)
def gold(y):
    """link matrix, start and end vectors of a known split"""
    N = len(y); G = np.zeros((N, N)); gb = np.zeros(N); ge = np.zeros(N); g0 = 0.; l = np.array([-1, -1])
    for j in range(N):
        v = int(y[j])
        if l[v] >= 0: G[l[v], j] = 1.
        elif j > 0: gb[j] = 1.
        l[v] = j
    for v in range(2):
        if l[v] >= 0: ge[l[v]] = 1.
        else: g0 = 1.
    return G, gb, ge, g0


@nb.njit(cache=True)
def comember(Y):
    """share of sampled splits in which i and j belong to the same resident"""
    n, N = Y.shape; Q = np.zeros((N, N))
    for r in range(n):
        for i in range(N):
            for j in range(i, N):
                if Y[r, i] == Y[r, j]: Q[i, j] += 1.
    for i in range(N):
        for j in range(i, N): Q[i, j] /= n; Q[j, i] = Q[i, j]
    return Q


@nb.njit(cache=True)
def consensus(Y):
    """the sampled split that agrees best with all the others, then a vote after matching the residents; also the certainty of every event"""
    n, N = Y.shape; best = -1.; m = 0; S = Y.astype(np.float64) * 2 - 1
    G = S @ S.T
    for i in range(n):
        v = np.abs(G[i]).sum()
        if v > best: best = v; m = i
    q = np.zeros(N)
    for r in range(n):
        g = 1. if G[r, m] >= 0 else -1.
        for t in range(N): q[t] += (S[r, t] * g + 1) / 2
    return q / n


@nb.njit(cache=True)
def _gain(a, n1, m1, N, R):
    """mean adjusted Rand index over R samples for a candidate with n1 ones; a[r] = overlap of the ones, m1[r] = ones of sample r"""
    T = N * (N - 1) / 2; rc = (n1 * (n1 - 1) + (N - n1) * (N - n1 - 1)) / 2; z = 0.
    for r in range(R):
        x = a[r]; b = n1 - x; c = m1[r] - x; d = N - x - b - c; s = (x * (x - 1) + b * (b - 1) + c * (c - 1) + d * (d - 1)) / 2; rr = (m1[r] * (m1[r] - 1) + (N - m1[r]) * (N - m1[r] - 1)) / 2; e = rc * rr / T; m = (rc + rr) / 2
        if m - e > 1e-9: z += (s - e) / (m - e)
    return z / R


@nb.njit(cache=True)
def min_risk(Y, extra, iters=40):
    """the split with the largest expected adjusted Rand index under the exact posterior. Starts from the best of the samples and the extra candidates, then flips tails, runs and single events while the expectation grows"""
    R, N = Y.shape; Yf = Y.astype(np.float64); m1 = np.zeros(R)
    for r in range(R): m1[r] = Yf[r].sum()
    best = -9.; y = np.zeros(N)
    for q in range(R + len(extra)):
        c = Yf[q] if q < R else extra[q - R].astype(np.float64); g = _gain(Yf @ c, c.sum(), m1, N, R)
        if g > best: best = g; y = c.copy()
    a = Yf @ y; n1 = y.sum(); d = np.zeros(R)
    for it in range(iters):
        top = best; lo = hi = -1
        d[:] = 0.; k = 0.                                                 # tails
        for t in range(N - 1, 0, -1):
            f = 1. - 2 * y[t]; k += f
            for r in range(R): d[r] += f * Yf[r, t]
            g = _gain(a + d, n1 + k, m1, N, R)
            if g > top + 1e-9: top = g; lo = t; hi = N
        t = 0
        while t < N:                                                      # runs of one resident and single events
            u = t
            while u < N and y[u] == y[t]: u += 1
            f = 1. - 2 * y[t]; d[:] = 0.
            for v in range(t, u):
                for r in range(R): d[r] += f * Yf[r, v]
                g = _gain(a + f * Yf[:, v], n1 + f, m1, N, R)
                if g > top + 1e-9: top = g; lo = v; hi = v + 1
            g = _gain(a + d, n1 + f * (u - t), m1, N, R)
            if g > top + 1e-9: top = g; lo = t; hi = u
            t = u
        if lo < 0: break
        for v in range(lo, hi): f = 1. - 2 * y[v]; a += f * Yf[:, v]; n1 += f; y[v] = 1 - y[v]
        best = top
    return y.astype(np.int64), best


class LogZ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, b, e, e0):
        S, Bb, E, E0 = [x.detach().double().numpy() for x in (s, b, e, e0)]; n, N = Bb.shape; Z = np.empty(n); M = np.empty((n, N, N)); mb = np.empty((n, N)); me = np.empty((n, N)); m0 = np.empty(n)
        for i in range(n): Z[i], M[i], mb[i], me[i], m0[i] = marginals(S[i], Bb[i], E[i], E0[i])
        T = [torch.from_numpy(x).to(s.dtype) for x in (M, mb, me, m0)]; ctx.save_for_backward(*T); return torch.from_numpy(Z).to(s.dtype), T[0].clone()

    @staticmethod
    def backward(ctx, g, _):
        M, mb, me, m0 = ctx.saved_tensors; return g[:, None, None] * M, g[:, None] * mb, g[:, None] * me, g * m0


def nll(s, b, e, e0, Y):
    """-log P(split) for every window and the link marginals (no gradient through the second output)"""
    Z, M = LogZ.apply(s, b, e, e0); G = [gold(y) for y in Y]; dt = s.dtype
    g = torch.from_numpy(np.stack([x[0] for x in G])).to(dt); gb = torch.from_numpy(np.stack([x[1] for x in G])).to(dt); ge = torch.from_numpy(np.stack([x[2] for x in G])).to(dt); g0 = torch.tensor([x[3] for x in G], dtype=dt)
    return Z - (torch.where(g > 0, s, torch.zeros_like(s)).sum((1, 2)) + (b * gb).sum(1) + (e * ge).sum(1) + e0 * g0), M.detach()


def _np(x): return [q.detach().double().numpy() for q in x]


def decode_best(s, b, e, e0): S, B, E, E0 = _np((s, b, e, e0)); return np.stack([viterbi(S[i], B[i], E[i], E0[i])[1] for i in range(len(B))])
def draw(s, b, e, e0, n=64, seed=0): S, B, E, E0 = _np((s, b, e, e0)); return np.stack([sample(S[i], B[i], E[i], E0[i], n, seed + i) for i in range(len(B))])
def decode_vote(s, b, e, e0, n=200, seed=0, prob=False): q = np.stack([consensus(Y) for Y in draw(s, b, e, e0, n, seed)]); return q if prob else (q > .5).astype(np.int64)


def decode_risk(s, b, e, e0, n=300, seed=0, value=False):
    S, B, E, E0 = _np((s, b, e, e0)); O = [min_risk(sample(S[i], B[i], E[i], E0[i], n, seed + i), viterbi(S[i], B[i], E[i], E0[i])[1][None].astype(np.int8)) for i in range(len(B))]
    return (np.stack([o[0] for o in O]), np.array([o[1] for o in O])) if value else np.stack([o[0] for o in O])


def greedy(s, b):
    """link by link, no look-ahead"""
    S, B = _np((s, b)); P = np.zeros(B.shape, np.int64)
    for i in range(len(B)):
        l = [0, -1]
        for j in range(1, B.shape[1]): v0 = S[i, l[0], j]; v1 = S[i, l[1], j] if l[1] >= 0 else B[i, j]; k = int(v1 > v0); P[i, j] = k; l[k] = j
    return P


if __name__ == '__main__':       # brute force over all 2^(N-1) splits
    import itertools
    r = np.random.default_rng(0); N = 11
    for rep in range(4):
        s = r.normal(size=(N, N)) * 2; b = r.normal(size=N); e = r.normal(size=N); e0 = r.normal(); V = []; Ys = [(0,) + q for q in itertools.product((0, 1), repeat=N - 1)]
        for y in Ys: G, gb, ge, g0 = gold(np.array(y)); V.append((G * s).sum() + (gb * b).sum() + (ge * e).sum() + g0 * e0)
        V = np.array(V); Zb = np.logaddexp.reduce(V); p = np.exp(V - Zb); Z, M, mb, me, m0 = marginals(s, b, e, e0); Mb = sum(pi * gold(np.array(y))[0] for pi, y in zip(p, Ys)); v, y = viterbi(s, b, e, e0); y = y if y[0] == 0 else 1 - y
        meb = sum(pi * gold(np.array(q))[2] for pi, q in zip(p, Ys))
        print('log Z %.10f %.10f | largest link-marginal gap %.1e, end gap %.1e | best %.8f %.8f same split %s' % (Z, Zb, abs(M - Mb).max(), abs(me - meb).max(), v, V.max(), tuple(y) == Ys[int(V.argmax())]))
        assert abs(Z - Zb) < 1e-8 and abs(M - Mb).max() < 1e-8 and abs(me - meb).max() < 1e-8 and abs(v - V.max()) < 1e-8 and tuple(y) == Ys[int(V.argmax())]
    N = 7; s = r.normal(size=(N, N)); b = r.normal(size=N); e = r.normal(size=N); e0 = 0.3; Ys = [(0,) + q for q in itertools.product((0, 1), repeat=N - 1)]; V = np.array([(gold(np.array(y))[0] * s).sum() + (gold(np.array(y))[1] * b).sum() + (gold(np.array(y))[2] * e).sum() + gold(np.array(y))[3] * e0 for y in Ys]); p = np.exp(V - np.logaddexp.reduce(V))
    Y = sample(s, b, e, e0, 400000, 1); k = (Y @ (2 ** np.arange(N))).astype(int); f = np.bincount(k, minlength=2 ** N) / len(k); print('largest gap between sampled and exact split probability %.5f' % max(abs(f[int(np.array(y) @ (2 ** np.arange(N)))] - q) for y, q in zip(Ys, p)))
    x = torch.randn(3, 9, 9, dtype=torch.float64, requires_grad=True); bb = torch.randn(3, 9, dtype=torch.float64, requires_grad=True); ee = torch.randn(3, 9, dtype=torch.float64, requires_grad=True); z = torch.randn(3, dtype=torch.float64, requires_grad=True); Y = np.random.default_rng(1).integers(0, 2, (3, 9))
    print('gradient check', torch.autograd.gradcheck(lambda *a: nll(*a, Y)[0], (x, bb, ee, z)))
    import time; s = r.normal(size=(128, 128)); b = r.normal(size=128); e = r.normal(size=128); marginals(s, b, e, 0.); t = time.time(); [marginals(s, b, e, 0.) for _ in range(200)]; print('marginals of 128 events: %.2f ms' % ((time.time() - t) * 5))
