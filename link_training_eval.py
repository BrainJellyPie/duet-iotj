"""Training with the exact layer against link-by-link training in households 2 to 12 (networks of the 50 homes). usage: link_training_eval.py"""
from lab import *
import pair_agreement as R3, couples2 as C2
from scipy.stats import wilcoxon
REV = CACHE + 'extra/'; O = pickle.load(open(REV + 'realbylink_0.pkl', 'rb')); P = pickle.load(open(REV + 'realeval.pkl', 'rb'))['V']; TEN = ['hh107', 'hh121', 'rw104', 'rw110', 'tm004', 'ihs06', 'ihs08', 'ihs09', 'mn50', 'mn83']; R = {}
for q, h in enumerate(['tulum'] + TEN):
    if not any(k[1] == h for k in O): continue
    if h == 'tulum': D, sens = C2.days_wide('tulum'); E = [a for a in D if ('net', h, a['name']) in O and (a['y'] == 0).any() and (a['y'] == 1).any()]
    else: f0 = REV + f'mix_new_{h}.pkl'; E, sens = pickle.load(open(f0 if os.path.exists(f0) else REV + f'household_{h}.pkl', 'rb'))['data']
    T = R3.table(E, {n: {a['name']: O[n, h, a['name']].astype(int) for a in E} for n in ('net', 'mix')}, sens[:, 0].astype(int) * 10 + sens[:, 1], True); R[2 + q] = {n: R3.agr(T[n])[0][:2] for n in T}
    print(2 + q, h, len(E), 'network: exact', P[2 + q]['network'][:2].round(3), 'by link', R[2 + q]['net'].round(3), '| with semi-Markov: exact', P[2 + q]['Duet'][:2].round(3), 'by link', R[2 + q]['mix'].round(3))
H = sorted(R); rng = np.random.default_rng(0)
for n, m in (('network', 'net'), ('Duet', 'mix')):
    for v, t in ((0, '<1 min'), (1, '1-5 min')): a, b = np.array([P[h][n][v] for h in H]), np.array([R[h][m][v] for h in H]); d = a - b; c = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]); print(n, t, 'exact %.3f by link %.3f difference %.3f [%.3f, %.3f] better in %d of %d p %.4f' % (a.mean(), b.mean(), d.mean(), *c, (d > 0).sum(), len(d), wilcoxon(d).pvalue))
