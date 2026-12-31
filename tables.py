"""Tables of the article and of the supplementary material that are computed from saved predictions, as plain text (standard output and cache/tables/). Every part needs only the files named in README.md.
The limits of the bootstrap intervals depend on the random draws and can differ from the article in the last digit.
usage: tables.py [part ...]     parts: homes ablation certainty decision simulated traindata stress day counts development rule sources subsets"""
import sys, glob
from lab import *
from scipy.stats import wilcoxon
MAIN = CACHE + 'main/'; EX = CACHE + 'extra/'; TXT = CACHE + 'tables/'; os.makedirs(TXT, exist_ok=True)
TRK = ['Hypothesis tracking', 'Factorial semi-Markov', 'Markov, greedy', 'Nearest sensor', 'sMRT tracker']; NET = ['Behavior cloning', 'Link classifier', 'Graph Transformer', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet']; TEN = ['hh107', 'hh121', 'rw104', 'rw110', 'tm004', 'ihs06', 'ihs08', 'ihs09', 'mn50', 'mn83']
NAME = {'Hypothesis tracking': 'Hypothesis tracker', 'Factorial semi-Markov': 'Factorial model', 'Markov, greedy': 'Greedy tracker', 'sMRT tracker': 'sMRT', 'Graph Transformer': 'Pair Transformer', 'network': 'Duet, network alone'}
nm = lambda n: NAME.get(n, n)


def ci(x, n=4000): x = np.asarray(x, float); r = np.random.default_rng(0); return np.nanpercentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])
def mc(x): lo, hi = ci(x); return f'{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]'
def holm(p): p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); k = 0; [q.__setitem__(j, (k := max(k, min(1., p[j] * (len(p) - i))))) for i, j in enumerate(o)]; return q
def saved(n, f): return np.load(MAIN + f'homes_{f}_0_{n}.npz'.replace(' ', '_'))
def by_home(z): s = score(z['test'], z['y']); return np.array([s[z['h'] == k].mean(0) for k in np.unique(z['h'])])
def homes(n):
    """ARI, accuracy, balanced accuracy, and link F1 of the 50 homes in the order of their index"""
    z = [saved(n, f) for f in range(5)]; return np.concatenate([by_home(q) for q in z])[np.argsort(np.concatenate([np.unique(q['h']) for q in z]))]
def agr(x): return (x[..., 0] / np.maximum(x[..., 1], 1) + x[..., 2] / np.maximum(x[..., 3], 1)) / 2


def part_homes(P):
    P('Table S-XIV and column 1 of Table II: 50 homes. ARI [95% CI], accuracy, balanced accuracy, link F1 | Duet minus method, homes in which Duet is better | Holm-corrected p for the four scores')
    X = {n: homes(n) for n in ['Duet'] + TRK + NET + ['One resident']}; p = np.array([holm([wilcoxon(X['Duet'][:, i], X[n][:, i]).pvalue for n in TRK + NET]) for i in range(4)]).T
    for n in sorted(X, key=lambda n: -X[n][:, 0].mean()): d = X['Duet'][:, 0] - X[n][:, 0]; P(f'{nm(n):22s}', mc(X[n][:, 0]), *['%.3f' % v for v in X[n][:, 1:].mean(0)], '' if n in ('Duet', 'One resident') else f'| {mc(d)} {(d > 0).sum()} | ' + ' '.join('%.1e' % v for v in p[(TRK + NET).index(n)]))


def part_ablation(P):
    P('Table S-XXV: change of the ARI without a part of Duet [95% CI], homes in which it is worse, p')
    for v, folds in (('link by link', range(5)), ('no rhythm', (0, 1)), ('no pair features', (0, 1)), ('no ON time', (0, 1)), ('no overlap', (0, 1)), ('homes 15', (0,)), ('homes 5', (0,))):
        d = np.concatenate([by_home(np.load(MAIN + f'abl_{f}_{v}.npz'.replace(' ', '_')))[:, 0] - by_home(saved('Duet', f))[:, 0] for f in folds]); P(f'{v:18s}', mc(d), f'{(d < 0).sum()} of {len(d)}', 'p %.2g' % wilcoxon(d).pvalue)


def part_certainty(P):
    P('Table S-XVI: mean ARI of the 10, 25, and 50% most certain windows'); K = pickle.load(open(CACHE + 'calib.pkl', 'rb')); s = K['dec']['risk']; c = np.array(K['cert']); o = np.argsort(-c); P('virtual couples, Duet', *['%.3f' % s[o[:int(len(s) * q)]].mean() for q in np.linspace(.05, 1, 20)[[1, 4, 9]]]); R = json.load(open(EX + 'realmore.json')); [P('real pairs,', nm(n), *['%.3f' % R[n][i] for i in (1, 4, 9)]) for n in ('Duet', 'Factorial semi-Markov')]
    from scipy.stats import spearmanr; b = K['bins']; P('rank correlation of certainty and ARI %.2f' % spearmanr(c, s)[0], '| mean difference between stated and observed probability: all pairs %.3f' % (np.abs(b[3][0] - b[3][1]).sum() / b[3][2].sum()), 'less than 1 min, 1 to 10 min, more than 10 min', *['%.3f' % (np.abs(b[l][0] - b[l][1]).sum() / b[l][2].sum()) for l in range(3)])


def part_decision(P):
    P('Table S-XXIV: ARI in the 50 homes by training and decision'); Q = pickle.load(open(EX + 'decode.pkl', 'rb')); X = {(t, k): np.concatenate([Q[t, k, f] for f in range(5)]) for t in ('exact', 'link') for k in ('risk', 'vote', 'best', 'greedy')}
    for k, l in (('risk', 'least expected error'), ('vote', 'majority of the draws'), ('best', 'most probable split'), ('greedy', 'one event after the other')): P(f'{l:26s} exact layer %.3f  link by link %.3f' % (X['exact', k].mean(), X['link', k].mean()))
    d = X['exact', 'risk'] - X['exact', 'best']; P('Duet, least expected error minus most probable split', mc(d), 'p %.1e' % wilcoxon(d).pvalue); O = pickle.load(open(EX + 'decision.pkl', 'rb')); [P(f'{k:32s} %.3f' % np.mean([O[k, f] for f in range(5)])) for k in sorted({q[0] for q in O})]


def part_simulated(P):
    P('Table S-XXIII: simulated homes, 400 windows'); Z = np.load(CACHE + 'bayes/bayes_0.npz'); T = np.load(EX + 'limit.npz'); P('true model, least expected error', mc(T['risk'])); P('true model, most probable split ', mc(T['best'])); P('difference', mc(T['risk'] - T['best']), '| expected ARI on further draws: %.3f and %.3f' % (T['er'].mean(), T['eb'].mean()))
    for n in ('Duet', 'Link classifier', 'Factorial semi-Markov', 'Hypothesis tracking', 'Deep clustering'): P(f'{nm(n):22s}', mc(score(Z[n], Z['y'])[:, 0]))


def part_traindata(P):
    import pair_agreement as R3, published as PB
    P('Table S-XXII: ARI of the network of Duet by its training data'); A = json.load(open(EX + 'variety.json')); O = pickle.load(open(EX + 'labeled_sessions.pkl', 'rb')); loc = lambda q, a: PB.local(np.asarray(q)[a['map']].astype(int), a['raw'], 16)[2]; T = R3.TEST; h = [np.load(MAIN + f'homes_{f}_0_Duet.npz') for f in range(5)]; z = [np.load(MAIN + f'apt_0_{s}_Duet.npz') for s in range(5)]; one = np.mean([np.load(EX + f'onehome_{k}.npy') for k in range(3)], 0)
    P('labeled sessions       16 sessions', mc(np.mean([[loc(O[s, a['name']], a) for a in T] for s in (0, 1, 2)], 0)), '| 50 homes', mc(A['labels50']), '| first group', mc(A['labels'])); P('virtual, apartment     16 sessions', mc(np.mean([[loc(q[f'adlmr_{a["name"]}_whole'], a) for a in T] for q in z], 0)), '| 50 homes', mc(A['apart50']), '| first group', mc(A['1']))
    P('1 CASAS home           first group', mc(one), 'each', *['%.3f' % np.load(EX + f'onehome_{k}.npy').mean() for k in range(3)]); [P(f'{k:2s} CASAS homes         first group', mc(A[k])) for k in ('5', '15', '53')]; P('53 CASAS homes         16 sessions', mc(np.mean([[loc(q[f'adlmr_{a["name"]}_whole'], a) for a in T] for q in h], 0)), '| 50 homes', mc(homes('Duet')[:, 0]))


def part_stress(P):
    P('Table S-XXVI: ARI under changed conditions'); R = [pickle.load(open(CACHE + f'robust/robust_{f}.pkl', 'rb')) for f in range(5)]; M_ = ['Duet', 'Deep clustering', 'DPRNN', 'Link classifier', 'Factorial semi-Markov', 'Hypothesis tracking']; P(f'{"":16s}', *M_, sep=' | ')
    def mean(k, m): return np.mean([np.nanmean(np.asarray(q[k]['ari'][m])[np.array(q[k]['h']) == h]) for q in R for h in sorted(set(q[k]['h']))])
    for k in R[0]:
        if k[0] in ('missed', 'false', 'sensors', 'length', 'history'): P(f'{k[0]:8s} {str(k[1]):6s}', *['%.3f' % mean(k, m) for m in M_])


@nb.njit
def _pairs(t, y, q, ED):
    n = len(ED) - 1; O = np.zeros((n, 4))
    for i in range(len(t)):
        k = 0
        for j in range(i + 1, len(t)):
            d = t[j] - t[i]
            if d >= ED[-1]: break
            while d >= ED[k + 1]: k += 1
            s = y[i] == y[j]; h = (q[i] == q[j]) == s; O[k, 1 if s else 3] += 1
            if h: O[k, 0 if s else 2] += 1
    return O


SPAN = np.array([0, 30, 60, 120, 300, 600, 1200, 2400, 4800, 9600, 21600, 43200.]); DAYM = ['Duet', 'Link classifier', 'Hypothesis tracking', 'Factorial semi-Markov', 'sMRT tracker', 'DPRNN', 'Deep clustering']
def whole_days(): return [x for f in range(5) for x in pickle.load(open(CACHE + f'day/day_{f}.pkl', 'rb'))]
def span(D):
    """agreement over all pairs of events of whole days by the time between them, one row per home"""
    h = np.array([d['home'] for d in D]); return {m: agr(np.array([np.sum([_pairs(d['t'].astype(float), d['y'].astype(np.int64), d['P'][m].astype(np.int64), SPAN) for d, g in zip(D, h) if g == k], 0) for k in np.unique(h)])) for m in DAYM}
def exchanges(d):
    """matching of the split to the truth by the majority of the 41 events around each event, and the events after which it changes"""
    z = np.where(d['P']['Duet'] == d['y'], 1., -1.); s = np.sign(np.convolve(z, np.ones(41), 'same')); s[s == 0] = 1; return s, np.where(s[1:] != s[:-1])[0]


def part_day(P):
    P('Table S-XXVII: whole days, agreement up to the given time (s)'); D = whole_days(); S = span(D); P(f'{"":8s}', *DAYM, sep=' | ')
    for i, e in enumerate(SPAN[1:]): P(f'{int(e):8d}', *['%.3f' % S[m][:, i].mean() for m in DAYM])
    P('ARI of the day', *['%.3f' % np.mean([d['ari'][m] for d in D]) for m in DAYM]); P('days', len(D), 'median number of events', np.median([len(d['t']) for d in D]), 'median number of exchanges', np.median([len(exchanges(d)[1]) for d in D]))


def part_counts(P):
    P('Table S-XXVIII: mean absolute error of the counts per window (moves, kitchen visits, bath visits, minutes together, pace) | p against Duet'); C_ = pickle.load(open(CACHE + 'care.pkl', 'rb')); X = dict(C_['pred']); F = pickle.load(open(EX + 'factor.pkl', 'rb'))['P']; X['Regression'] = F['trees']; X['Constant factor'] = F['factor']; h, t = C_['home'], C_['true']; u = np.unique(h); f = lambda x: np.array([np.nanmean(x[h == k], 0) for k in u]); E = {n: f(np.abs(x - t)) for n, x in X.items()}; P(f'{"true mean":22s}', *['%.2f' % v for v in np.nanmean(f(t), 0)])
    for n in sorted(E, key=lambda n: np.nanmean(E[n], 0)[0]): P(f'{nm(n):22s}', *['%.2f' % v for v in np.nanmean(E[n], 0)], '' if n == 'Duet' else '| ' + ' '.join('%.1e' % wilcoxon(E[n][:, c], E['Duet'][:, c]).pvalue for c in range(5)))
    o = f(X['One resident'] - t)[:, 0].mean(); P('moves of the log read as one resident: signed error %+.2f, %.0f%% of the true mean; removed by Duet %.0f%%' % (o, 100 * o / f(t)[:, 0].mean(), 100 - 100 * E['Duet'][:, 0].mean() / E['One resident'][:, 0].mean()))


def household(h):
    """splits of a household for the main evaluation: further days where they exist, otherwise the days of households.py"""
    f = EX + f'mix_new_{h}.pkl'; new = os.path.exists(f); Z = pickle.load(open(f if new else EX + f'household_{h}.pkl', 'rb'))
    if not new: Z.update({k: v for k, v in pickle.load(open(EX + f'mix_old_{h}.pkl', 'rb')).items() if k[0] == 'Duet mixed'})
    return Z, new


def part_development(P):
    import pair_agreement as R3, published as PB
    P('Table S-VII, third row: ARI of the ten development sessions, network alone (mean of five trainings), factorial model, sMRT'); D = [a for a in R3.A if a['name'] in R3.DEV]; S = R3.splits('apt', 'adlmr', D); f = lambda n: np.mean([PB.local(np.asarray(S[n][a['name']])[a['map']].astype(int), a['raw'], 16)[2] for a in D]); P('%.3f %.3f %.3f' % (np.mean([f(f'Duet {s}') for s in range(5)]), f('Factorial semi-Markov'), f('sMRT tracker')))
    P('Table S-VII, last row: first scored days of households 3 to 12, less than 1 min and 1 to 5 min apart, mean of the households'); A = {n: [] for n in ('Duet', 'Factorial semi-Markov', 'sMRT tracker')}
    for h in TEN: Z = pickle.load(open(EX + f'household_{h}.pkl', 'rb')); E, sens = Z['data']; T = R3.table(E, {n: {a['name']: Z[n, a['name']].astype(int) for a in E} for n in A}, sens[:, 0].astype(int) * 10 + sens[:, 1], True); [A[n].append(R3.agr(T[n])[0][:2]) for n in A]
    [P(f'{"Duet, network alone" if n == "Duet" else nm(n):22s}', *['%.3f' % v for v in np.mean(x, 0)]) for n, x in A.items()]


def part_rule(P):
    P('Table S-IX: share of correct pairs of inferred sources, median [quartiles], homes with at least ten pairs'); R = pickle.load(open(EX + 'rulevariants.pkl', 'rb'))
    for v in ('used', 'stricter'):
        for a, l in ((0, '<1 min'), (1, '1-5 min')): x = {k: np.array([R[h][v][a, k, k] / R[h][v][a, k].sum() for h in R if R[h][v][a, k].sum() >= 10]) for k in (1, 0)}; P(f'{v:9s} {l:8s}', *[f'{m} %.3f [%.3f, %.3f] %d homes' % (np.median(x[k]), *np.percentile(x[k], [25, 75]), len(x[k])) for k, m in ((1, 'same source'), (0, '| different sources'))])


def part_sources(P):
    P('Table S-XXI: the same pairs of events with inferred and with true sources: mean, Duet minus method [95% CI], homes in which Duet is better, p'); MS = ['Duet', 'Factorial semi-Markov', 'Hypothesis tracking', 'Link classifier', 'sMRT tracker']; X = {}
    for f in sorted(glob.glob(EX + 'rulesplit_*.pkl')):
        h = os.path.basename(f)[10:-4]; S = pickle.load(open(f, 'rb')); O, sens = pickle.load(open(EX + f'rule_{h}.pkl', 'rb')); room = sens[:, 0].astype(int) * 10 + sens[:, 1]; X[h] = {m: np.zeros((2, 2, 4)) for m in MS}
        for a in O[:5]:
            n = len(S['Duet', a['name']]); a = {k: (v if k == 'name' else v[:n]) for k, v in a.items()}; k = np.where(a['y'] >= 0)[0]; i, j = np.triu_indices(len(k), 1); i, j = k[i], k[j]; dt = a['t'][j] - a['t'][i]; q = (a['g'][i] == a['g'][j]) & (room[a['s'][i]] != room[a['s'][j]]) & (dt < 300); i, j, v = i[q], j[q], (dt[q] >= 60).astype(int)
            for m in MS:
                p = np.asarray(S[m, a['name']]).astype(int); s = p[i] == p[j]
                for r, y in enumerate((a['y'], a['z'])):
                    ref = y[i] == y[j]
                    for b in (0, 1): e = v == b; X[h][m][r, b] += [(s & ref & e).sum(), (ref & e).sum(), (~s & ~ref & e).sum(), (~ref & e).sum()]
    for b, l in ((0, '<1 min'), (1, '1-5 min')):
        hs = [h for h in X if X[h]['Duet'][:, b][:, [1, 3]].min() >= 10]; W = {m: np.array([agr(X[h][m][:, b]) for h in hs]) for m in MS}; P(l, len(hs), 'homes')
        for m in MS: d = W['Duet'] - W[m]; P(f'  {nm(m):22s}', *[f'{r} %.3f' % W[m][:, k].mean() + ('' if m == 'Duet' else f' {mc(d[:, k])} {(d[:, k] > 0).sum()} p %.2g' % wilcoxon(d[:, k]).pvalue) for k, r in ((0, 'inferred'), (1, '| true'))])


def part_subsets(P):
    P('Table S-XX: households with days that had not been scored before, and all households under the stricter rule: mean, Duet minus method [95% CI], households in which Duet is better, p'); V = pickle.load(open(EX + 'realeval.pkl', 'rb'))['V']; S = pickle.load(open(EX + 'strictrule.pkl', 'rb')); I = S['INFO']
    for title, U, sel in (('days not scored before', V, lambda b: [h for h in I if I[h]['new']]), ('stricter rule', S['V'], lambda b: [h for h in I if min(I[h]['pairs'][b]) >= 10])):
        for b, l in ((0, '<1 min'), (1, '1-5 min')):
            hs = sel(b); P(title, l, 'households', hs)
            for n in ['Duet', 'network'] + TRK + NET: x = np.array([U[h][n][b] for h in hs]); d = np.array([U[h]['Duet'][b] for h in hs]) - x; P(f'  {nm(n):22s} %.3f' % x.mean(), '' if n == 'Duet' else f'{mc(d)} {(d > 0).sum()} p %.3f' % wilcoxon(d).pvalue)


if __name__ == '__main__':
    parts = sys.argv[1:] or [k[5:] for k in list(globals()) if k.startswith('part_')]
    for k in parts:
        L_ = []
        def P(*a, sep=' '): L_.append(sep.join(str(x) for x in a)); print(L_[-1], flush=True)
        globals()['part_' + k](P); print(); open(TXT + k + '.txt', 'w').write('\n'.join(L_) + '\n')
