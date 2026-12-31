"""Numbers of Figures 2 to 7, computed from saved predictions and written to figures/figN_data.json; the scripts figures/figN.py draw them.
usage: figure_data.py [2 3 4 5 6 7]"""
import sys
from lab import *
import real as RL, tables as TA
MAIN = CACHE + 'main/'; EX = CACHE + 'extra/'; TRK, NET = TA.TRK, TA.NET


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, np.ndarray): return plain(x.tolist())
    if isinstance(x, (float, np.floating)): return None if x != x else float(x)
    return x.item() if isinstance(x, np.generic) else x
def put(n, d): json.dump(plain(d), open(os.path.join(HERE, 'figures', f'fig{n}_data.json'), 'w'), separators=(',', ':')); print('figure', n)
def lims(x, r, n=4000): x = np.asarray(x); return np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def fig2():
    """a virtual couple of the test apartment on the floor plan, a virtual couple of a test home, and the succession statistic of the apartment"""
    XY = {'M1': (1082, 588), 'M2': (942, 439), 'M3': (942, 272), 'M4': (942, 119), 'M5': (1126, 116), 'M6': (1126, 272), 'M7': (1126, 438), 'M8': (1267, 508), 'M9': (1320, 436), 'M10': (1320, 272), 'M11': (1315, 117), 'M12': (1520, 113), 'M13': (1514, 270), 'M14': (1514, 435), 'M15': (1466, 587), 'M16': (1466, 649), 'M17': (1467, 832), 'M18': (1465, 987), 'M19': (1265, 984), 'M20': (1261, 1122), 'M21': (1080, 986), 'M22': (1083, 832), 'M23': (1082, 650), 'M24': (1081, 1178), 'M25': (918, 1177), 'M26': (925, 1027), 'M51': (1460, 1159), 'D7': (1605, 840), 'D8': (1328, 658), 'D9': (1328, 700), 'D10': (1328, 791), 'D11': (1554, 1155), 'D12': (1180, 692), 'D13': (935, 514), 'D14': (1619, 930), 'D15': (1619, 990), 'D16': (1604, 682)}      # positions on Chinook.jpg, in pixels
    raw, solo = load_apartment(); N = raw['names']; Z = np.load(MAIN + 'apt_0_0_Duet.npz'); P = np.array([(XY[n][1], XY[n][0] - 838) for n in N], float); who = sorted({k.split('/')[0] for k in solo}); pm = np.random.default_rng(99).permutation(len(who)); te = sorted(k for k in solo if k.split('/')[0] in {who[i] for i in pm[:60]}); VH = Homes({'test': [solo[n] for n in te]}, {'test': raw['sens']}); wv, _ = testset(VH, ['test'], 320, 21, shift=300., both=.9); assert (np.stack([w[3] for w in wv]) == Z['y']).all()
    # example window: above the median, both participants with many events and at least nine sensors, far apart on the floor plan
    sv = score(Z['test'], Z['y'])[:, 0]; bl = np.array([min(b.mean(), 1 - b.mean()) for b in Z['y']]); apart = np.array([np.linalg.norm(P[w[1]][w[3] == 0].mean(0) - P[w[1]][w[3] == 1].mean(0)) for w in wv]); both = np.array([min(len(np.unique(w[1][w[3] == v])) for v in (0, 1)) for w in wv]); pc = np.array([(sv <= v).mean() * 100 for v in sv]); c = np.where((pc > 65) & (pc < 88) & (bl > .36) & (both >= 9))[0]; i = c[np.argmax(apart[c] / 300 + both[c] / 8.)]; y = Z['y'][i].astype(int); q = Z['test'][i].astype(int); q = q if (q == y).mean() >= .5 else 1 - q; plan = dict(P=P, s=wv[i][1], truth=y, duet=q, known=y >= 0, ari=sv[i], median=np.median(sv), percentile=pc[i])
    H = load_homes(); _, F_ = split_homes(H.names); w0, h0 = testset(H, F_[0], 32, 21); V = np.load(MAIN + 'homes_0_0_Duet.npz'); sr = score(V['test'], V['y'])[:, 0]; T0 = np.array([(w[0][-1] - w[0][0]) / 60 for w in w0]); hid = np.array([(w[4] > 0).sum() for w in w0]); nroom = np.array([len(np.unique(H.sens[h][:, 0][w[1]])) for w, h in zip(w0, h0)]); c = np.where((np.abs(sr - .55) < .12) & (T0 > 25) & (T0 < 80) & (nroom >= 5) & (hid >= 8))[0]; i = c[np.argsort(-hid[c])[0]]; t, s, u, yy, o = w0[i]; pr = V['test'][i].astype(int); pr = pr if (pr == yy).mean() > .5 else 1 - pr; rm = H.sens[h0[i]][:, 0][s]
    r = np.random.default_rng(3); A = Homes({'x': list(solo.values())}, {'x': raw['sens']}); R = correlogram([A.couple('x', r, 300.)[:2] for _ in range(60)]) * 2; n = len(N); o_ = np.lexsort((P[:, 1], P[:, 0])); at = lambda a, b: np.exp(R[N.index(a), N.index(b)])
    put(2, dict(plan=plan, couple=dict(t=(t - t[0]) / 60, on=u / 60, room=rm, truth=yy, duet=pr, hides=o, rooms={int(x): TYPES[x] for x in np.unique(rm)}, ari=sr[i]), rhythm=np.maximum(R[:n, :n].max(-1)[o_][:, o_], 0), delay=dict(sec=np.sqrt(np.maximum(EDGES[:-1], .5) * EDGES[1:]), next=at('M16', 'M17'), far=at('M7', 'M17'))))


def fig3():
    """scores of the 50 homes, certainty, and ARI by the share of changes of the resident and of masking events"""
    X = {n: TA.homes(n) for n in ['Duet'] + TRK + NET + ['One resident']}; names = sorted(X, key=lambda n: -X[n][:, 0].mean()); best = [n for n in names if n != 'Duet'][0]; H = load_homes(); _, F_ = split_homes(H.names); W = [w for f in range(5) for w in testset(H, F_[f], 32, 21)[0]]; z = {n: [TA.saved(n, f) for f in range(5)] for n in ('Duet', best, 'Factorial semi-Markov', 'Deep clustering')}; h = np.concatenate([q['h'] for q in z['Duet']]); y = np.concatenate([q['y'] for q in z['Duet']]); assert all((w[3] == b).all() for w, b in zip(W, y))
    r = np.random.default_rng(0); jit, cis = {}, {}
    for n in [n for n in names if n != 'Graph Transformer'] + ['Graph Transformer']: jit[n] = r.uniform(.07, .33, 50) if n != 'One resident' else []; cis[n] = lims(X[n][:, 0], r)
    win = {n: np.concatenate([score(q['test'], q['y'])[:, 0] for q in v]) for n, v in z.items()}
    def trend(x, ed):
        o = {}
        for n in win:
            m, b = [], []
            for a, c in zip(ed[:-1], ed[1:]): i = (x >= a) & (x < c); v = np.array([win[n][i & (h == k)].mean() for k in np.unique(h[i])]); m.append(v.mean()); b.append(lims(v, r, 1500))
            o[n] = dict(x=[np.median(x[(x >= a) & (x < c)]) * 100 for a, c in zip(ed[:-1], ed[1:])], y=m, band=np.array(b).T)
        return o
    K = pickle.load(open(CACHE + 'calib.pkl', 'rb')); s = K['dec']['risk']; o = np.argsort(-np.array(K['cert'])); g = np.linspace(.05, 1, 20)
    put(3, dict(names=[n for n in names if n != 'One resident'] + ['One resident'], homes=X, ci=cis, jitter=jit, sensors=[len(H.sens[H.names[k]]) for k in np.unique(h)], best=best, switch=trend(np.array([(np.diff(b) != 0).mean() for b in y]), np.r_[0, .06, .12, .18, .24, .32, 1.]), hidden=trend(np.array([(w[4] > 0).mean() for w in W]), np.r_[0, .008, .024, .05, .09, 1.]), cert=dict(x=g * 100, best=[np.sort(s)[::-1][:int(len(s) * k)].mean() for k in g], duet=[s[o[:int(len(s) * k)]].mean() for k in g], all=s.mean())))


def fig4():
    """training and decision, simulated homes, stated probabilities, and the parts of Duet"""
    r = np.random.default_rng(0); Q = pickle.load(open(EX + 'decode.pkl', 'rb')); cross = {t: {k: np.concatenate([Q[t, k, f] for f in range(5)]) for k in ('risk', 'best', 'vote', 'greedy')} for t in ('exact', 'link')}
    B = np.load(CACHE + 'bayes/bayes_0.npz'); true = np.load(EX + 'limit.npz')['best']; sim = {'Bayes risk': true, **{n: score(B[n], B['y'])[:, 0] for n in ('Duet', 'Link classifier', 'Deep clustering', 'Hypothesis tracking', 'Factorial semi-Markov')}}      # the first entry is the most probable split under the true probabilities
    b = pickle.load(open(CACHE + 'calib.pkl', 'rb'))['bins']; q = b[3][2] / b[3][2].sum(); lines = [(b[l][0][m] / b[l][2][m], b[l][1][m] / b[l][2][m]) for l in range(3) for m in [b[l][2] > 50]]; LAB = [('link by link', 'link by link', range(5)), ('no rhythm', 'no statistic', (0, 1)), ('no pair features', 'no pair features', (0, 1)), ('no ON time', 'no ON time', (0, 1)), ('no overlap', 'no masking', (0, 1))]; d = [np.concatenate([TA.by_home(np.load(MAIN + f'abl_{f}_{v}.npz'.replace(' ', '_')))[:, 0] - TA.by_home(TA.saved('Duet', f))[:, 0] for f in fs]) for v, _, fs in LAB]
    put(4, dict(cross=cross, cross_ci={t: {k: lims(v, r) for k, v in x.items()} for t, x in cross.items()}, sim=dict(methods=list(sim), ari=[v.mean() for v in sim.values()], ci=[lims(v, r) for v in sim.values()]), sim_limit=true.mean(), calib=dict(hist=q / q.max() * .42, lines=lines), parts=dict(dots=[np.c_[x, i + r.uniform(-.25, .25, len(x))] for i, x in enumerate(d)], mean=[x.mean() for x in d], ci=[lims(x, r) for x in d], labels=[l for _, l, _ in LAB])))


def fig5():
    """timing of the detectors; the other panels are written by realeval.py"""
    D = json.load(open(EX + 'fig5_part.json')); T = pickle.load(open(CACHE + 'timing.pkl', 'rb')); g = np.logspace(0, 4, 68); D['timing'] = {}
    for k, n in (('casas', 'solo'), ('couple', 'couple'), ('replay', 'replay')): h = np.histogram(T[k], g)[0]; h = h / h.sum(); D['timing'][n] = [np.sqrt(g[1:] * g[:-1]), np.convolve(np.r_[h[0], h, h[-1]], [.25, .5, .25], 'valid')]
    z = np.mean([np.load(EX + f'onehome_{k}.npy') for k in range(3)], 0); w = D['variety']; w['names'] = ['apt.', 'apt.', '1', '5', '15', '53']; w['mean'].insert(2, z.mean()); w['ci'].insert(2, lims(z, np.random.default_rng(0), 10000)); put(5, D)


def fig6():
    """changed conditions"""
    R = [pickle.load(open(CACHE + f'robust/robust_{f}.pkl', 'rb')) for f in range(5)]; SH = [('Factorial semi-Markov', 'Factorial'), ('Hypothesis tracking', 'Hypotheses'), ('Deep clustering', 'Clustering'), ('DPRNN', 'DPRNN'), ('Link classifier', 'Link classifier'), ('Duet', 'Duet')]; r = np.random.default_rng(0); O = {}
    def home(k, m): return np.array([np.nanmean(np.asarray(q[k]['ari'][m])[np.array(q[k]['h']) == h]) for q in R for h in sorted(set(q[k]['h']))])
    for kind, vals, zero, scale, names in (('missed', (.05, .1, .2, .3, .4), True, 100, False), ('false', (.05, .1, .2, .3), True, 100, False), ('sensors', (.2, .4, .6), True, 100, False), ('length', (32, 64, 128, 256), False, 1, True), ('history', (0, 1, 2, 4, 8, 24), False, 1, True)):
        keys = ([('missed', 0.)] if zero else []) + [('missed', 0.) if (kind, v) == ('length', 128) else (kind, v) for v in vals]; x = np.arange(len(vals)) if names else np.r_[0, np.array(vals) * scale]; Z = {l: np.array([home(k, m) for k in keys]) for m, l in SH}; pad = .05 * (x[-1] - x[0]); O[kind] = dict(ticks=[str(v) for v in vals] if names else None, xlim=[x[0] - pad, x[-1] + pad], band=np.array([lims(v, r, 1500) for v in Z['Duet']]).T, **{l: [x, v.mean(1)] for l, v in Z.items()})
    put(6, O)


def fig7():
    """a whole day, agreement by time, and counts"""
    r = np.random.default_rng(0); D = TA.whole_days(); S = TA.span(D); ex = [TA.exchanges(d) for d in D]; sw = np.array([len(e[1]) for e in ex]); nr = np.array([len(np.unique(d['room'])) for d in D]); loc = np.array([(np.where(e[0] > 0, d['P']['Duet'], 1 - d['P']['Duet']) == d['y']).mean() for d, e in zip(D, ex)]); c = np.where((np.abs(sw - np.median(sw)) <= 1) & (nr >= 6) & (np.abs(loc - np.median(loc)) < .03))[0]; i = c[np.argmin([len(D[k]['t']) for k in c])]; x = D[i]; t = x['t'] / 3600 + 4; order = [k for k in (0, 1, 2, 5, 3, 4, 6, 7, 8, 9) if (x['room'] == k).any()][:6]      # a day with a typical number of exchanges and a typical share of correct events
    day = dict(t=t, truth=x['y'].astype(int), duet=x['P']['Duet'].astype(int), side=ex[i][0], cut=ex[i][1], room=x['room'], rooms={k: TYPES[k] for k in order}, order=order, t0=max(4, np.floor(t.min())), t1=min(np.ceil(t.max()), 30)); short = {'Deep clustering': 'Clustering', 'Factorial semi-Markov': 'Factorial'}; mid = np.sqrt(np.maximum(TA.SPAN[:-1], 12) * TA.SPAN[1:])
    C_ = pickle.load(open(CACHE + 'care.pkl', 'rb')); X = dict(C_['pred']); F = pickle.load(open(EX + 'factor.pkl', 'rb'))['P']; X['Regression'] = F['trees']; X['Constant factor'] = F['factor']; h = C_['home']; E = {n: np.nanmean([np.nanmean(np.abs(v - C_['true'])[h == k], 0) for k in np.unique(h)], 0) for n, v in X.items()}; ms = MS7; put(7, dict(day=day, span={'x': mid, **{short.get(m, m): dict(y=S[m].mean(0), band=np.array([lims(S[m][:, k], r, 3000) for k in range(len(mid))]).T) for m in ('Deep clustering', 'Link classifier', 'Factorial semi-Markov', 'Duet')}}, left=dict(methods=ms, Q=[100 * E[m] / E['One resident'] for m in ms]), real=json.load(open(EX + 'realcounts.json'))))


MS7 = ['Duet', 'Link classifier', 'Markov, greedy', 'Hypothesis tracking', 'Factorial semi-Markov', 'Regression', 'Constant factor']
if __name__ == '__main__':
    for k in sys.argv[1:] or '234567': globals()['fig' + k]()
