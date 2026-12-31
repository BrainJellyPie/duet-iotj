"""Trackers, which never see a source: assignment by the 10-s statistic, sMRT, and methods with the semi-Markov model of one resident, which is counted in single-resident days."""
import numpy as np, numba as nb, torch
import chains as C

GAPS = np.log1p(np.array([1, 2, 4, 8, 16, 32, 64, 128, 300, 900, 3600.]))


def solo_table(H, homes, days=20):
    """semi-Markov model of ONE resident: p(next room type, same sensor?, gap | room type), counted in the first `days` days of every home"""
    K = np.full((10, 10, 2, 12), .3)
    for h in homes:
        S = H.sens[h][:, 0]
        for t, s, u in H.rec[h][:days]:
            g = np.digitize(np.log1p(np.maximum(np.diff(t), 0)), GAPS); a, b = S[s[:-1]], S[s[1:]]; np.add.at(K, (a, b, (s[:-1] == s[1:]) * 1, g), 1)
    return np.log(K / K.sum((1, 2, 3), keepdims=True))


def table_scores(f, TB, rhythm=0., lag=0.):
    a = f['a'][..., 0].numpy(); s = f['s'].numpy(); t = f['t'].numpy(); d = np.maximum(t[:, None] - t[:, :, None], 0); S = TB[a[:, :, None], a[:, None], (s[:, :, None] == s[:, None]) * 1, np.digitize(np.log1p(d), GAPS)]
    return S + rhythm * f['P'][..., 10].numpy() + lag * f['P'][..., 14].numpy()


def markov(f, TB, rhythm=0., how='flow', b0=-5., K=16, lag=0.):
    S = torch.from_numpy(table_scores(f, TB, rhythm, lag)); B, N, _ = S.shape; b = torch.full((B, N), b0, dtype=torch.float64); z = b * 0
    if how == 'flow': return C.decode_best(S, b, z, z[:, 0])
    if how == 'risk': return C.decode_risk(S, b, z, z[:, 0])
    if how == 'greedy': return C.greedy(S, b)
    return np.stack([beam(S[i].numpy(), b0, K) for i in range(B)])


@nb.njit(cache=True)
def beam(S, b0, K):
    """multiple-hypothesis tracking: keep the K best partial splits"""
    N = S.shape[0]; H = np.zeros((1, N), np.int8); sc = np.zeros(1); l = np.array([[0, -1]])
    for j in range(1, N):
        n = len(sc); v = np.empty(2 * n)
        for h in range(n):
            for k in (0, 1): v[2 * h + k] = sc[h] + (S[l[h, k], j] if l[h, k] >= 0 else b0)
        o = np.argsort(-v)[:K]; H2 = np.empty((len(o), N), np.int8); s2 = v[o]; l2 = np.empty((len(o), 2), np.int64)
        for q in range(len(o)): h = o[q] // 2; k = o[q] % 2; H2[q] = H[h]; H2[q, j] = k; l2[q] = l[h]; l2[q, k] = j
        H, sc, l = H2, s2, l2
    return H[0].astype(np.int64)


def nearest(f, tau=.02):
    """nearest-sensor tracker: the event goes to the resident whose last sensor is most closely related by the 10-s statistic"""
    S = f['P'][..., 10] - tau * (f['t'][:, None] - f['t'][:, :, None]).clamp(min=0); return C.greedy(S, torch.full(f['t'].shape, -1.))


def vectors(Rm, n, k=3):
    """sensor vectors from the anonymous log: spectral factor of the positive values of the 10-s statistic"""
    A = np.maximum((Rm + Rm.T) / 2, 0)[:n, :n]; w, v = np.linalg.eigh(A); o = np.argsort(-w)[:k]; V = np.zeros((len(Rm), k)); V[:n] = v[:, o] * np.sqrt(np.maximum(w[o], 0)); m = np.linalg.norm(V, axis=1, keepdims=True); return V / np.maximum(m, 1e-6)


def smrt(f, T, q=.02, r=.1, cache={}):
    """sMRT for two residents: constant-velocity Gaussian tracks in the sensor-vector space, one event at a time, assigned by the predictive likelihood"""
    P = []
    for i in range(len(f['h'])):
        h = int(f['h'][i])
        if (id(T), h) not in cache: cache[(id(T), h)] = vectors(T.R[h, :, :, 0].numpy(), int((T.S[h].abs().sum(-1) > 0).sum().clamp(min=2)) + 1)
        P.append(_track(cache[(id(T), h)][f['s'][i].numpy()], f['t'][i].numpy().astype(float), q, r))
    return np.stack(P)


@nb.njit(cache=True)
def _track(z, t, q, r):
    N, D = z.shape; m = np.zeros((2, D)); v = np.zeros((2, D)); p = np.array([[r, 0., .01], [4., 0., .01]]); l = np.array([t[0], t[0]]); m[0] = z[0]; Y = np.zeros(N, np.int64)      # per-axis covariance [pos, cross, vel]
    for j in range(1, N):
        best = -1e18; w = 0
        for k in (0, 1):
            d = min((t[j] - l[k]) / 10., 30.); pp = p[k, 0] + 2 * d * p[k, 1] + d * d * p[k, 2] * .1 + q * d; s = pp + r; e = ((z[j] - m[k] - v[k] * min(d, 1.)) ** 2).sum(); a = -.5 * e / s - .5 * D * np.log(s)
            if a > best: best = a; w = k
        k = w; d = min((t[j] - l[k]) / 10., 30.); pp = min(p[k, 0] + q * d + d * d * p[k, 2] * .1, 4.); g = pp / (pp + r); x = z[j] - m[k]; m[k] = m[k] + g * x; v[k] = .5 * v[k] + .1 * g * x; p[k, 0] = (1 - g) * pp; l[k] = t[j]; Y[j] = k
    return Y


CLASSIC = ['One resident', 'Nearest sensor', 'sMRT tracker', 'Markov, greedy', 'Hypothesis tracking', 'Factorial semi-Markov']


def run(name, f, T, TB, cfg):
    if name == 'One resident': return np.zeros(f['t'].shape, np.int64)
    if name == 'Nearest sensor': return nearest(f, cfg.get('tau', .02))
    if name == 'sMRT tracker': return smrt(f, T, cfg.get('q', .02), cfg.get('r', .1))
    if name == 'Markov, greedy': return markov(f, TB, cfg.get('g_rh', 0.), 'greedy', cfg.get('g_b0', -5.), lag=cfg.get('g_lag', 0.))
    if name == 'Hypothesis tracking': return markov(f, TB, cfg.get('h_rh', 0.), 'beam', cfg.get('h_b0', -5.), lag=cfg.get('h_lag', 0.))
    if name == 'Factorial semi-Markov': return markov(f, TB, cfg.get('f_rh', 0.), cfg.get('f_how', 'flow'), cfg.get('f_b0', -5.), lag=cfg.get('f_lag', 0.))
