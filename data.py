"""Virtual couples. Two days of one home with a single resident are overlaid at the level of the sensor state: a binary sensor reports whether anybody is in its view,
so the log of the couple is the logical OR of both days. An onset that falls while the sensor is already on is masked, as in a real home."""
import json, os, pickle
import numpy as np, numba as nb, torch
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ.get('DUET_DATA', os.path.join(HERE, 'data')), '')           # recordings, see README.md
CACHE = os.path.join(os.environ.get('DUET_CACHE', os.path.join(HERE, 'cache')), '')        # everything that the scripts write
os.makedirs(CACHE + 'extra', exist_ok=True)
TYPES = ['bath', 'bed', 'kitchen', 'living', 'office', 'dining', 'hall', 'entry', 'laundry', 'other']
L = 128; HOLD = 5.0; SMAX = 48


def setting(name):
    """a setting chosen in the design homes; a file written to the cache by the tuning scripts takes the place of the one in settings/"""
    f = CACHE + name; return json.load(open(f if os.path.exists(f) else os.path.join(HERE, 'settings', name)))


@nb.njit(cache=True)
def overlay(ta, sa, ua, tb, sb, ub, hold):
    """OR of two (onset, sensor, duration) records. Returns merged onset, sensor, duration, source of the visible onset, and how many onsets of the other resident it masks"""
    n = len(ta) + len(tb); T = np.empty(n); S = np.empty(n, np.int64); E = np.empty(n); Y = np.empty(n, np.int8); H = np.zeros(n, np.int16); last = np.full(64, -1); i = j = m = 0
    while i < len(ta) or j < len(tb):
        if j >= len(tb) or (i < len(ta) and ta[i] <= tb[j]): t = ta[i]; s = sa[i]; e = t + ua[i]; y = 0; i += 1
        else: t = tb[j]; s = sb[j]; e = t + ub[j]; y = 1; j += 1
        k = last[s]
        if k >= 0 and t <= E[k] + hold:
            if e > E[k]: E[k] = e
            if y != Y[k]: H[k] += 1
            continue
        T[m] = t; S[m] = s; E[m] = e; Y[m] = y; last[s] = m; m += 1
    return T[:m], S[:m], E[:m] - T[:m], Y[:m], H[:m]


@nb.njit(cache=True)
def rerecord(ta, sa, ua, ya, hold, on, dead):
    """what a detector with a dead time reports: after an onset it stays on for on[s] seconds and does not report until dead[s] seconds have passed; dead[s] = 0 leaves the sensor as it is"""
    n = len(ta); keep = np.zeros(n, np.bool_); last = np.full(64, -1e18); u = ua.copy()
    for i in range(n):
        s = sa[i]
        if dead[s] > 0:
            if ta[i] >= last[s] + dead[s]: keep[i] = True; last[s] = ta[i]; u[i] = on[s]
            elif ta[i] + ua[i] > last[s] + dead[s] + 1.: keep[i] = True; last[s] = last[s] + dead[s]; ta[i] = last[s]; u[i] = on[s]      # presence lasts beyond the dead time: the detector fires again at its end
        else: keep[i] = True
    return keep, u


@nb.njit(cache=True)
def since_same(t, s):
    o = np.full(len(t), 3600.); l = np.full(64, -1.)
    for i in range(len(t)):
        if l[s[i]] >= 0: o[i] = t[i] - l[s[i]]
        l[s[i]] = t[i]
    return o


EMPTY = (np.empty(0), np.empty(0, np.int64), np.empty(0, np.float64))


def debounce(d, hold=HOLD): t, s, u, _, _ = overlay(d[0].astype(np.float64), d[1].astype(np.int64), d[2].astype(np.float64), *EMPTY, hold); return t, s, u


class Homes:
    """records[h] = list of single-resident days; all windows are drawn inside one home"""
    def __init__(s, records, sens): s.rec = records; s.sens = sens; s.names = sorted(records); s.R = {}; s.det = {}

    def couple(s, h, r, shift=5400., other=None):
        D = s.rec[h]; a, b = r.choice(len(D), 2, False); A = D[a]; B = (s.rec[other][r.integers(len(s.rec[other]))] if other else D[b]); q = r.uniform(-shift, shift)
        return s.view(h, overlay(A[0], A[1], A[2], B[0] + q, B[1], B[2], HOLD))

    def view(s, h, w):
        """the merged presence as the detectors of this home report it"""
        if h not in s.det: return w
        t = w[0].copy(); k, u = rerecord(t, w[1], w[2], w[3], HOLD, *s.det[h]); o = np.argsort(t[k], kind='stable'); return t[k][o], w[1][k][o], u[k][o], w[3][k][o], w[4][k][o]

    def window(s, h, r, n=L, lo=.15, shift=5400., both=0., **k):
        """both > 0: at least this share of the window's events falls into the time in which both records run"""
        for _ in range(2000 if both else 200):
            t, c, u, y, o = s.couple(h, r, shift, **k)
            if len(t) <= n + 1: continue
            i = r.integers(0, len(t) - n); m = y[i:i + n].mean()
            if both:
                v = t[i:i + n]; z = y[i:i + n]
                if z.min() == z.max() or ((v >= max(v[z == 0][0], v[z == 1][0])) & (v <= min(v[z == 0][-1], v[z == 1][-1]))).mean() < both: continue
            if lo < m < 1 - lo: return t[i:i + n], c[i:i + n], u[i:i + n], y[i:i + n].astype(np.int64), o[i:i + n]
        return None

    def rhythm(s, h, r=None, n=12, streams=None, shift=5400.):
        """succession statistic: which sensor follows which, counted in anonymous logs of two residents and compared with chance. No source is used."""
        r = r or np.random.default_rng(0); streams = streams or [s.couple(h, r, shift)[:2] for _ in range(n)]; s.R[h] = np.concatenate([rhythm_from(streams), correlogram(streams)], -1); return s.R[h]


EDGES = np.array([0., 1., 2., 4., 8., 16., 32., 64., 128., 300., 600.])


@nb.njit(cache=True)
def _lags(t, c, K, q, edges):
    for i in range(len(t)):
        q[c[i]] += 1; j = i + 1; k = 0
        while j < len(t) and t[j] - t[i] < 600.:
            while t[j] - t[i] >= edges[k + 1]: k += 1
            K[c[i], c[j], k] += 1.; j += 1


def correlogram(streams, a=2.):
    """how much more often sensor b fires a given time after sensor a than chance allows. The chance level is read at lags of 5 to 10 minutes, where one person's walk no longer shows"""
    K = np.zeros((SMAX, SMAX, 10)); q = np.zeros(SMAX)
    for t, c in streams: _lags(np.asarray(t, float), np.asarray(c, np.int64), K, q, EDGES)
    w = np.diff(EDGES); e = (K[..., 9:] + K.transpose(1, 0, 2)[..., 9:]) / 2 / w[9] * w; return np.log((K + a) / (e + a)).clip(-4, 4).astype(np.float32) / 2


def rhythm_from(streams):
    A = np.zeros((SMAX, SMAX)); B = np.zeros((SMAX, SMAX)); q = np.zeros(SMAX)
    for t, c in streams: _count(np.asarray(t, float), np.asarray(c, np.int64), A, B, q)
    e = q[:, None] * q[None] / max(q.sum(), 1); a = np.log((A + 1) / (e * A.sum() / e.sum() + 1)); b = np.log((B + 1) / (e * B.sum() / e.sum() + 1)); return np.stack([a, b], -1).clip(-4, 4).astype(np.float32) / 2


@nb.njit(cache=True)
def _count(t, c, A, B, q):
    for i in range(len(t)):
        q[c[i]] += 1
        if i + 1 < len(t): B[c[i], c[i + 1]] += np.exp(-(t[i + 1] - t[i]) / 30.)
        j = i + 1
        while j < len(t) and t[j] - t[i] < 10.: A[c[i], c[j]] += 1.; j += 1


def pack(W, hid):
    """list of windows -> arrays; hid = index of the home in the sensor and rhythm tables"""
    return dict(t=np.stack([w[0] for w in W]), s=np.stack([w[1] for w in W]), u=np.stack([w[2] for w in W]), y=np.stack([w[3] for w in W]), o=np.stack([w[4] for w in W]), h=np.asarray(hid))


class Table:
    """per-home sensor attributes and rhythm, padded"""
    def __init__(s, names, sens, R, prior=None):
        s.prior = prior
        s.names = list(names); s.ix = {h: i for i, h in enumerate(s.names)}; n = len(s.names); s.S = np.zeros((n, SMAX, 3), np.int64); s.R = np.zeros((n, SMAX, SMAX, 12), np.float32)
        for h, i in s.ix.items(): k = len(sens[h]); s.S[i, :k] = sens[h]; s.R[i] = R[h]
        s.S = torch.from_numpy(s.S); s.R = torch.from_numpy(s.R)


NP = 16; GAPS = torch.from_numpy(np.log1p(np.array([1, 2, 4, 8, 16, 32, 64, 128, 300, 900, 3600.]))).float(); LAG = torch.from_numpy(EDGES[1:]).float()


def feats(b, T, i=slice(None), pairs=True):
    t = b['t'][i].astype(np.float64); s = b['s'][i]; u = b['u'][i]; h = torch.from_numpy(np.asarray(b['h'][i])); B, N = t.shape
    dt = np.diff(t, axis=1, prepend=t[:, :1]); ls = np.stack([since_same(t[k], s[k]) for k in range(B)]); hod = ((t / 3600 + 4) % 24) / 24 * 2 * np.pi
    X = torch.from_numpy(np.stack([np.log1p(np.maximum(dt, 0)) / 4, np.log1p(ls) / 6, np.log1p(u) / 5, np.sin(hod), np.cos(hod)], -1)).float()
    s_ = torch.from_numpy(s.astype(np.int64)); a = T.S[h[:, None], s_]; t0 = torch.from_numpy(t - t[:, :1]).float(); end = t0 + torch.from_numpy(u.astype(np.float32))
    R = T.R[h[:, None, None], s_[:, :, None], s_[:, None]]
    if not pairs: return dict(X=X, a=a, P=None, t=t0, s=s_, y=b['y'][i] if 'y' in b else None, R=R[..., 0], h=h)
    d = t0[:, None] - t0[:, :, None]; g = t0[:, None] - end[:, :, None]; n = torch.arange(N)[None] - torch.arange(N)[:, None]; same = (s_[:, :, None] == s_[:, None]).float(); room = ((a[:, :, None, 0] == a[:, None, :, 0]) & (a[:, :, None, 1] == a[:, None, :, 1])).float()
    nxt = torch.where((same > 0) & (n > 0), n.float(), torch.tensor(1e4)).min(2).values; stale = (nxt[:, :, None] < n).float()          # the sensor of i has fired again before j
    Rt = R.transpose(1, 2); ad = d.abs(); k = torch.bucketize(d.clamp(min=0), LAG, right=True); lag = torch.where((k < 10) & (d >= 0), R[..., 2:].gather(-1, k.clamp(max=9)[..., None])[..., 0], torch.zeros_like(d))
    ty = a[..., 0]; pr = T.prior[ty[:, :, None], ty[:, None], same.long(), torch.bucketize(torch.log1p(d.clamp(min=0)), GAPS, right=True)] / 5 + 1 if T.prior is not None else torch.zeros_like(d)
    P = torch.stack([torch.log1p(ad) / 6, torch.exp(-ad / 5), torch.exp(-ad / 30), torch.sign(g) * torch.log1p(g.abs()) / 6, (g < 0).float(), torch.log1p(n.abs().float()).expand(B, -1, -1) / 5, same, room, stale, (n > 0).float().expand(B, -1, -1), R[..., 0], Rt[..., 0], R[..., 1], Rt[..., 1], lag, pr], -1)
    return dict(X=X, a=a, P=P, t=t0, s=s_, y=b['y'][i] if 'y' in b else None, R=R[..., 0], h=h)


def load_homes():
    H = pickle.load(open(CACHE + 'homes.pkl', 'rb')); rec = {h: [debounce(d) for d in v['days']] for h, v in H.items()}; rec = {h: [d for d in v if len(d[0]) >= 100] for h, v in rec.items()}
    return Homes({h: v for h, v in rec.items() if len(v) >= 10}, {h: v['sens'] for h, v in H.items()})


def split_homes(names, seed=2026, nd=13, folds=5):
    """13 design homes, in which all settings are chosen, and five groups of ten test homes"""
    p = np.random.default_rng(seed).permutation(sorted(names)); d = sorted(p[:nd]); T = p[nd:]; return d, [sorted(T[f::folds]) for f in range(folds)]


def load_apartment(clean=True, block=300., least=3):
    """visits of single participants. The examiner walks through the entrance and the stairs (M24, M25, M26); blocks of 5 min with events of these sensors are removed"""
    R = pickle.load(open(CACHE + 'real_raw.pkl', 'rb')); solo = {a['name']: debounce((a['t'] - a['t'][0], a['s'], a['u'])) for a in R['solo']}
    if not clean: return R, solo
    ex = [R['names'].index(x) for x in ('M24', 'M25', 'M26')]; O = {}
    for k, (t, s, u) in solo.items():
        b = (t // block).astype(int); n = b[-1] + 1; bad = np.zeros(n, bool); bad[b[np.isin(s, ex)]] = True; i = 0; c = 0
        while i < n:
            if bad[i]: i += 1; continue
            j = i
            while j < n and not bad[j]: j += 1
            m = (b >= i) & (b < j)
            if j - i >= least and m.sum() >= 40: O[f'{k}/{c}'] = (t[m] - t[m][0], s[m], u[m]); c += 1
            i = j
    return R, O


if __name__ == '__main__':
    import time
    H = load_homes(); d, F = split_homes(H.names); print(len(H.names), 'homes', sum(map(len, H.rec.values())), 'days', sum(len(x[0]) for v in H.rec.values() for x in v), 'events'); print('design', *d); [print('fold', i, *f) for i, f in enumerate(F)]
    r = np.random.default_rng(0); t0 = time.time(); W = [H.window(h, r) for h in H.names for _ in range(20)]; print('windows/s %.0f' % (len(W) / (time.time() - t0)), 'failed', sum(w is None for w in W)); W = [w for w in W if w]
    print('minutes per window', np.percentile([(w[0][-1] - w[0][0]) / 60 for w in W], [10, 50, 90]).round(1), 'share B %.2f' % np.mean([w[3].mean() for w in W]), 'switch rate %.3f' % np.mean([(np.diff(w[3]) != 0).mean() for w in W]), 'masked onsets per event %.3f' % np.mean([w[4].mean() for w in W]))
