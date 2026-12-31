"""Reference results. usage: reference_tests.py part
apart     the networks trained with virtual couples of the test apartment, applied to the 50 homes
factor    counts corrected without a split: one factor per count, or a regression on features of the anonymous log
decision  least expected error for the scores of the link classifier and of the factorial model
pairs     virtual couples of the test apartment under the score of the real pairs (windows of 16 events)"""
import sys, json, time
from lab import *
import classic as K, real as RL
part = sys.argv[1]; MAIN = CACHE + 'main/'; OUT = CACHE + 'extra/'
def load(w, n='Duet'): net = M.make(n); net.load_state_dict(torch.load(w)); return net.eval()
def homes_set(): H = load_homes(); d, F_ = split_homes(H.names); return H, d, F_, tables(H, H.names)
rg = np.random.default_rng(0); ci = lambda x: np.percentile(np.asarray(x)[rg.integers(0, len(x), (4000, len(x)))].mean(1), [2.5, 97.5]).round(3)

if part == 'apart':
    H, d, F_, T = homes_set(); O = {}
    for s in range(5):
        net = load(MAIN + f'apt_0_{s}_Duet.pt'); z = []
        for f in range(5): W, hs = testset(H, F_[f], 32, 21); B = pack(W, [T.ix[h] for h in hs]); z.append(score(predict(net.split, B, T), B['y'])[:, 0].reshape(10, 32).mean(1))
        O[s] = np.concatenate(z); print('one apartment, training', s, 'ARI in the 50 homes %.4f' % O[s].mean(), flush=True)
    m = np.mean(list(O.values()), 0); print('mean', m.mean().round(4), ci(m)); pickle.dump(O, open(OUT + 'apart.pkl', 'wb'))

if part == 'factor':
    from care import numbers; from sklearn.ensemble import GradientBoostingRegressor; from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    H, d, F_, T = homes_set(); C_ = pickle.load(open(CACHE + 'care.pkl', 'rb')); hh = C_['home']; one, tru, du, lk = C_['pred']['One resident'], C_['true'], C_['pred']['Duet'], C_['pred']['Link classifier']
    def desc(t, room, rt, h): q = np.diff(t); return np.r_[numbers(t, room, rt, np.zeros(len(t), int)), t[-1] - t[0], len(np.unique(room)), np.bincount(rt, minlength=10) / len(t), (q < 5).mean(), (q < 15).mean(), (q < 60).mean(), np.median(q), len(H.sens[h])]
    def ws(homes, n, seed): W, h = testset(H, homes, n, seed); X = []; Y = []; [(lambda a: (X.append(desc(t, a[:, 0].astype(int) * 100 + a[:, 1], a[:, 0].astype(int), x)), Y.append(numbers(t, a[:, 0].astype(int) * 100 + a[:, 1], a[:, 0].astype(int), y))))(H.sens[x][s]) for (t, s, u, y, o), x in zip(W, h)]; return np.nan_to_num(np.array(X)), np.array(Y), h
    Q = {}; allh = d + [h for f in F_ for h in f]
    for G in [d] + F_: X_, Y_, h_ = ws(G, 32, 21); h_ = np.array(h_); [Q.__setitem__(h, (X_[h_ == h], Y_[h_ == h])) for h in G]
    P = {k: np.zeros_like(tru) for k in ('factor', 'ridge', 'trees')}
    for f in range(5):
        tr = [h for h in allh if h not in F_[f]]; X = np.concatenate([Q[h][0] for h in tr]); Y = np.concatenate([Q[h][1] for h in tr]); te = np.concatenate([Q[h][0] for h in F_[f]]); k = np.concatenate([np.where(hh == h)[0] for h in F_[f]])
        for c in range(5):
            o = np.isfinite(Y[:, c]) & np.isfinite(X[:, c]); cand = np.linspace(0, 2, 201); P['factor'][k, c] = te[:, c] * cand[np.argmin([np.abs(X[o, c] * v - Y[o, c]).mean() for v in cand])] if c != 3 else np.median(Y[o, c])
            P['ridge'][k, c] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))).fit(X[o], Y[o, c]).predict(te); P['trees'][k, c] = GradientBoostingRegressor(loss='absolute_error', n_estimators=300, max_depth=3, learning_rate=.05, subsample=.5, random_state=0).fit(X[o], Y[o, c]).predict(te)
        print('group', f, flush=True)
    assert np.allclose(np.nan_to_num(np.concatenate([Q[h][0][:, :5] for f in F_ for h in f])[:, [0, 1, 2]]), np.concatenate([one[hh == h][:, [0, 1, 2]] for f in F_ for h in f]))
    P.update(one=one, Duet=du, link=lk); E = {k: np.array([np.nanmean(np.abs(v - tru)[hh == h], 0) for h in np.unique(hh)]) for k, v in P.items()}
    from scipy.stats import wilcoxon
    for k, e in E.items(): print('%-8s' % k, 'mean error', np.nanmean(e, 0).round(2), 'left %', (100 * np.nanmean(e, 0) / np.nanmean(E['one'], 0)).round(0), 'p against Duet', [('%.1e' % wilcoxon(e[:, c], E['Duet'][:, c]).pvalue) if k != 'Duet' else '' for c in range(5)])
    cor = {k: [np.mean([np.corrcoef(np.nan_to_num(v[hh == h][:, c]), np.nan_to_num(tru[hh == h][:, c]))[0, 1] for h in np.unique(hh) if v[hh == h][:, c].std() > 0 and np.nan_to_num(tru[hh == h][:, c]).std() > 0]) for c in range(5)] for k, v in P.items()}; print('correlation inside a home', {k: np.round(v, 2).tolist() for k, v in cor.items()}); pickle.dump(dict(P=P, true=tru, home=hh), open(OUT + 'factor.pkl', 'wb'))

if part == 'decision':
    H, d, F_, T = homes_set(); CFG = setting('classic_cfg.json'); O = {}
    for f in range(5):
        W, hs = testset(H, F_[f], 32, 21); V = pack(W, [T.ix[h] for h in hs]); net = load(CACHE + f'main/homes_{f}_0_Link_classifier.pt', 'Link classifier'); TB = K.solo_table(H, d + [h for i, q in enumerate(F_) if i != f for h in q])
        def link(b): S, b_, e, e0 = net.scores(b); z = torch.zeros_like(b_); return M.C.decode_risk(S, z, z, e0 * 0, n=500)
        O['link classifier, best', f] = predict(net.split, V, T); O['link classifier, least error', f] = predict(link, V, T)
        for how in ('flow', 'risk'): O['factorial, ' + how, f] = predict(lambda b: K.markov(b, TB, CFG.get('f_rh', 0.), how, CFG.get('f_b0', -5.), lag=CFG.get('f_lag', 0.)), V, T)
        for k in [k for k in O if k[1] == f]: O[k] = score(O[k], V['y'])[:, 0].reshape(10, 32).mean(1)
        print(f, {k[0]: round(float(v.mean()), 4) for k, v in O.items() if k[1] == f}, flush=True)
    for k in sorted({k[0] for k in O}): x = np.concatenate([O[k, f] for f in range(5)]); print(k, x.mean().round(4), ci(x))
    pickle.dump(O, open(OUT + 'decision.pkl', 'wb'))

if part == 'pairs':
    import run_all_duet_experiments as RA
    H, tr, T, TB, V, ad, sd = RA.setup('apt', 0)
    names = ['Duet', 'sMRT tracker', 'Factorial semi-Markov', 'Link classifier', 'Hypothesis tracking', 'Behavior cloning', 'Conv-TasNet', 'Deep clustering', 'Graph Transformer', 'DPRNN', 'TF-GridNet', 'Markov, greedy', 'Nearest sensor']; Z = {}
    def w16(P, Y): return np.mean([ari(p_[i:i + 16], y_[i:i + 16]) for p_, y_ in zip(P, Y) for i in range(0, 113, 4) if 0 < y_[i:i + 16].mean() < 1])
    for n in names:
        f = MAIN + f'apt_0_0_{n}.npz'.replace(' ', '_'); z = np.load(f); k = [x for x in z.files if x == 'test'][0]; Z[n] = (score(z[k], V['y'])[:, 0].mean(), w16(z[k].astype(int), V['y'])); print('%-22s virtual pairs of the apartment: ARI128 %.3f ARI16 %.3f' % (n, *Z[n]), flush=True)
