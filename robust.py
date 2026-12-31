"""Changed conditions with the networks of the main comparison, which are not trained again. usage: robust.py fold"""
import sys, json, time
from lab import *
import classic as K
fold = int(sys.argv[1]); OUT = CACHE + 'robust/'; os.makedirs(OUT, exist_ok=True); CFG = setting('classic_cfg.json'); H = load_homes(); d, F_ = split_homes(H.names); te = F_[fold]; tr = d + [h for i, f in enumerate(F_) if i != fold for h in f]; TB = K.solo_table(H, tr); T = tables(H, H.names); NW = 16
NET = ['Duet', 'Deep clustering', 'DPRNN', 'Link classifier']; CL = ['Factorial semi-Markov', 'Hypothesis tracking']; nets = {}
for n in NET: net = M.make(n); net.load_state_dict(torch.load(CACHE + 'main/homes_%d_0_%s.pt' % (fold, n.replace(' ', '_')))); nets[n] = net.eval()


def make(kind, v, n=L):
    W, h = [], []
    for x in te:
        r = np.random.default_rng([91, fold, sum(map(ord, x))]); g = 0; S = len(H.sens[x]); tries = 0
        keep = np.ones(S, bool)
        if kind == 'sensors' and v > 0: q = np.random.default_rng([17, sum(map(ord, x))]).permutation(S); keep[q[:int(round(v * S))]] = False
        while g < NW and tries < 400:
            tries += 1; t, s, u, y, o = H.couple(x, r); y = y.astype(np.int64)
            if kind == 'missed': m = np.random.default_rng([g, tries]).random(len(t)) >= v; t, s, u, y, o = t[m], s[m], u[m], y[m], o[m]
            if kind == 'sensors': m = keep[s]; t, s, u, y, o = t[m], s[m], u[m], y[m], o[m]
            if kind == 'false' and v > 0:
                k = int(v * len(t)); q = np.random.default_rng([g, tries]); i = q.integers(0, len(t), k); t = np.r_[t, t[i] + q.uniform(-60, 60, k)]; s = np.r_[s, q.integers(0, S, k)]; u = np.r_[u, np.full(k, 2.)]; y = np.r_[y, np.full(k, -1)]; o = np.r_[o, np.zeros(k, o.dtype)]; j = np.argsort(t, kind='stable'); t, s, u, y, o = t[j], s[j], u[j], y[j], o[j]
            if len(t) <= n + 1: continue
            i = r.integers(0, len(t) - n); z = y[i:i + n]; m = z[z >= 0].mean()
            if .15 < m < .85: W.append((t[i:i + n], s[i:i + n], u[i:i + n], z, o[i:i + n])); h.append(T.ix[x]); g += 1
    return pack(W, h)


def run(V, T):
    O = {}
    for n in NET: O[n] = predict(nets[n].split, V, T, pairs=getattr(nets[n], 'pairs', True), bs=32)
    for n in CL: O[n] = predict(lambda f: K.run(n, f, T, TB, CFG), V, T, bs=32)
    return {n: np.array([ari(p, y) for p, y in zip(P, V['y'])]) for n, P in O.items()}


R = {}; t0 = time.time()
for kind, vals in (('missed', (0., .05, .1, .2, .3, .4)), ('false', (.05, .1, .2, .3)), ('sensors', (.2, .4, .6)), ('length', (32, 64, 256))):
    for v in vals:
        V = make(kind, v) if kind != 'length' else make('none', 0, v); o = run(V, T); R[(kind, v)] = dict(ari=o, h=[T.names[i] for i in V['h']]); print(kind, v, {k: round(float(np.nanmean(x)), 3) for k, x in o.items()}, '%.0fs' % (time.time() - t0), flush=True)
V = make('none', 0)
for n in (0, 1, 2, 4, 8, 24):
    RR = {h: (H.rhythm(h, np.random.default_rng([6, sum(map(ord, h))]), n) if n else np.zeros((SMAX, SMAX, 12), np.float32)) for h in te}; T2 = Table(H.names, H.sens, {h: RR.get(h, np.zeros((SMAX, SMAX, 12), np.float32)) for h in H.names}); o = run(V, T2); R[('history', n)] = dict(ari=o, h=[T.names[i] for i in V['h']]); print('history', n, {k: round(float(np.nanmean(x)), 3) for k, x in o.items()}, flush=True)
pickle.dump(R, open(OUT + f'robust_{fold}.pkl', 'wb'))
