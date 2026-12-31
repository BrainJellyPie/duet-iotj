"""Simulated homes: the two ways to choose a split under the true probabilities, with more draws and a wider search. Paired over the 400 windows. Run after bayes.py."""
from bayes import *
V = make_pool(te, 400, np.random.default_rng(seed + 50)); Z0 = np.load(OUT + 'bayes_0.npz'); assert (Z0['y'] == V['y']).all()
E = lambda S, d: np.mean([ari(x, d) for x in S[:400]]); B, R_, eb, er = [], [], [], []
for i, (t, s, h) in enumerate(zip(V['t'], V['s'], V['h'])):
    q = truth_scores(WD[T.names[h]], t, s); Y = M.C.sample(*q, 4000, 1000 + i); v = M.C.viterbi(*q)[1]; k = M.C.min_risk(Y[:3000], v[None].astype(np.int8), 100)[0]; B.append(ari(v, V['y'][i])); R_.append(ari(k, V['y'][i])); S = np.asarray(Y[3000:]).astype(int); eb.append(E(S, v)); er.append(E(S, k))
B, R_, eb, er = map(np.array, (B, R_, eb, er)); r = np.random.default_rng(0); ci = lambda x: np.percentile(x[r.integers(0, len(x), (4000, len(x)))].mean(1), [2.5, 97.5]).round(3); D = score(Z0['Duet'], V['y'])[:, 0]
print('most probable %.3f' % B.mean(), ci(B), 'least expected error %.3f' % R_.mean(), ci(R_), 'difference %.3f' % (R_ - B).mean(), ci(R_ - B)); print('expected ARI on fresh draws: most probable %.3f, least expected error %.3f' % (eb.mean(), er.mean())); print('Duet %.3f' % D.mean(), 'share of the limit %.3f' % (D.mean() / R_.mean()), 'limit minus Duet %.3f' % (R_ - D).mean(), ci(R_ - D)); np.savez(CACHE + 'extra/limit.npz', best=B, risk=R_, eb=eb, er=er)
