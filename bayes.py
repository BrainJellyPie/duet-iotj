"""Simulated homes in which the true probabilities are known. Every resident is a Markov renewal process: from sensor a the next sensor is b with probability q(b|a), and the gap is log-normal with parameters of (a, b).
Both are counted in the single-resident days of one home, so the simulated home keeps the transitions and the gaps of a real one. For two such residents the probability of a split has exactly the form of the exact layer
(link score = log density of the next event, score of the last event = log survival to the end of the window), so the true probabilities can be computed and any method can be compared with them.
usage: bayes.py seed steps"""
import sys, json, time
from lab import *
import classic as K
from scipy.stats import norm
seed, steps = (int(sys.argv[1]), int(sys.argv[2])) if __name__ == '__main__' else (0, 1500); OUT = CACHE + 'bayes/'; os.makedirs(OUT, exist_ok=True)
H = load_homes(); d, F_ = split_homes(H.names); r = np.random.default_rng(seed)


def world(h):
    S = len(H.sens[h]); A = np.full((S, S), .02); m = np.zeros((S, S)); v = np.zeros((S, S)); n = np.zeros((S, S))
    for t, s, u in H.rec[h]:
        g = np.log(np.maximum(np.diff(t), .3)); a, b = s[:-1], s[1:]; np.add.at(A, (a, b), 1); np.add.at(n, (a, b), 1); np.add.at(m, (a, b), g); np.add.at(v, (a, b), g * g)
    M = (m.sum()) / n.sum(); V = v.sum() / n.sum() - M * M; mu = (m + 3 * M) / (n + 3); sd = np.sqrt(np.maximum((v + 3 * (V + M * M)) / (n + 3) - mu * mu, .05)); return dict(q=A / A.sum(1, keepdims=True), mu=mu, sd=np.minimum(sd, 2.), p0=A.sum(1) / A.sum(), S=S)


def resident(w, r, n=420):
    s = [r.choice(w['S'], p=w['p0'])]; t = [r.uniform(0, 60)]
    for _ in range(n): b = r.choice(w['S'], p=w['q'][s[-1]]); t.append(t[-1] + np.exp(r.normal(w['mu'][s[-1], b], w['sd'][s[-1], b]))); s.append(b)
    return np.array(t), np.array(s)


def couple(w, r, n=L):
    while True:
        (ta, sa), (tb, sb) = resident(w, r, n), resident(w, r, n); t = np.r_[ta, tb]; s = np.r_[sa, sb]; y = np.r_[np.zeros(len(ta)), np.ones(len(tb))].astype(int); o = np.argsort(t, kind='stable'); t, s, y = t[o][:n], s[o][:n], y[o][:n]
        if .15 < y.mean() < .85 and t[-1] < min(ta[-1], tb[-1]): return t, s, np.full(n, .5), y, np.zeros(n, np.int16)


def truth_scores(w, t, s):
    """exact link, start and end scores. Both residents start in the first minute, so the first event of the second one follows the uniform start law"""
    N = len(t); g = np.maximum(t[None] - t[:, None], 1e-9); mu = w['mu'][s[:, None], s[None]]; sd = w['sd'][s[:, None], s[None]]; S = np.log(w['q'][s[:, None], s[None]]) + norm.logpdf(np.log(g), mu, sd) - np.log(g); b = np.where(t < 60, np.log(w['p0'][s] / 60), -1e6)
    e = np.array([np.log(np.maximum((w['q'][s[i]] * norm.sf(np.log(max(t[-1] - t[i], 1e-9)), w['mu'][s[i]], w['sd'][s[i]])).sum(), 1e-300)) for i in range(N)]); e[-1] = 0.; return S, b, e, -1e6


hs = [h for f in F_ for h in f]; tr, te = hs[:36], hs[36:48]; WD = {h: world(h) for h in tr + te}; HM = Homes({h: [0] for h in WD}, {h: H.sens[h] for h in WD})
R = {h: np.concatenate([f([couple(WD[h], np.random.default_rng([seed, i, 77]))[:2] for i in range(40)]) for f in (rhythm_from, correlogram)], -1) for h in WD}
TB = np.full((10, 10, 2, 12), .3)
for h in tr:
    for i in range(12): t, s = resident(WD[h], r); c = H.sens[h][:, 0][s]; np.add.at(TB, (c[:-1], c[1:], (s[:-1] == s[1:]) * 1, np.digitize(np.log1p(np.diff(t)), K.GAPS)), 1)
TB = np.log(TB / TB.sum((1, 2, 3), keepdims=True)); T = Table(list(WD), {h: H.sens[h] for h in WD}, R, torch.from_numpy(TB).float())
def make_pool(homes, n, r): W = []; h = []; [(h.append(T.ix[x]), W.append(couple(WD[x], r))) for x in (homes[r.integers(len(homes))] for _ in range(n))]; return pack(W, h)
if __name__ == '__main__':
    t0 = time.time(); V = make_pool(te, 400, np.random.default_rng(seed + 50)); Q = [truth_scores(WD[T.names[h]], t, s) for t, s, h in zip(V['t'], V['s'], V['h'])]; O = {'y': V['y']}
    O['Bayes best'] = np.stack([M.C.viterbi(S, b, e, e0)[1] for S, b, e, e0 in Q]); O['Bayes vote'] = np.stack([(M.C.consensus(M.C.sample(S, b, e, e0, 200, i)) > .5) * 1 for i, (S, b, e, e0) in enumerate(Q)]); nl = []
    O['Bayes risk'] = np.stack([M.C.min_risk(M.C.sample(S, b, e, e0, 500, i), M.C.viterbi(S, b, e, e0)[1][None].astype(np.int8), 60)[0] for i, (S, b, e, e0) in enumerate(Q)])
    for (S, b, e, e0), y in zip(Q, V['y']): G, gb, ge, g0 = M.C.gold(y); nl.append(M.C.marginals(S, b, e, e0)[0] - ((G * np.where(G > 0, S, 0)).sum() + (gb * b).sum() + (ge * e).sum() + g0 * e0))
    O['nll_Bayes'] = np.array(nl) / L; print('Bayes nll %.4f ARI best %.4f risk %.4f, set up %.0fs' % (O['nll_Bayes'].mean(), score(O['Bayes best'], V['y'])[:, 0].mean(), score(O['Bayes risk'], V['y'])[:, 0].mean(), time.time() - t0), flush=True)
    P = make_pool(tr, steps * 16, np.random.default_rng(seed + 90)); print('pool %.0fs' % (time.time() - t0), flush=True); CFG = setting('classic_cfg.json')
    for n in ['Factorial semi-Markov', 'Hypothesis tracking']: O[n] = predict(lambda f: K.run(n, f, T, TB, CFG), V, T); print(n, score(O[n], V['y'])[:, 0].mean(), flush=True)
    for n in ['Duet', 'Deep clustering', 'Link classifier']:
        torch.manual_seed(seed); net = M.make(n); t0 = time.time(); fit(net, P, T, steps, seed=seed); O[n] = predict(net.split, V, T, pairs=getattr(net, 'pairs', True))
        if n == 'Duet':
            x = []
            with torch.no_grad():
                for i in range(0, 400, 50): f = feats(V, T, np.arange(i, i + 50)); x.append(M.C.nll(*net(f)[-1], f['y'])[0].numpy() / L)
            O['nll_Duet'] = np.concatenate(x); print('Duet nll %.4f' % O['nll_Duet'].mean(), flush=True)
        print('%-20s ARI %.4f %.0fs' % (n, score(O[n], V['y'])[:, 0].mean(), time.time() - t0), flush=True)
    np.savez_compressed(OUT + f'bayes_{seed}.npz', **{k: np.asarray(v) for k, v in O.items()})
