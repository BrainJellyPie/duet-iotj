"""Households 3 to 12 with the stricter rule: an event of the other resident must itself be marked with another activity. The splits are those of the main evaluation; only the known sources change. usage: strictrule.py"""
from lab import *
import households as HH, pair_agreement as R3
from scipy.stats import wilcoxon
REV = CACHE + 'extra/'; TRK = ['Hypothesis tracking', 'Factorial semi-Markov', 'Markov, greedy', 'Nearest sensor', 'sMRT tracker']; NET = ['Behavior cloning', 'Link classifier', 'Graph Transformer', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet']; TEN = ['hh107', 'hh121', 'rw104', 'rw110', 'tm004', 'ihs06', 'ihs08', 'ihs09', 'mn50', 'mn83']; V, X, INFO = {}, {}, {}
for q, h in enumerate(TEN):
    f = REV + f'mix_new_{h}.pkl'; new = os.path.exists(f); Z = pickle.load(open(f if new else REV + f'household_{h}.pkl', 'rb'))
    if not new: Z.update({k: v for k, v in pickle.load(open(REV + f'mix_old_{h}.pkl', 'rb')).items() if k[0] == 'Duet mixed'})
    E, sens = Z['data']; D, s2 = HH.load(h, HH.GAP, True); D = {a['name']: a for a in D}; assert (s2 == sens).all(); S = []
    for a in E: b = D[a['name']]; assert len(b['t']) == len(a['t']) and np.allclose(b['t'], a['t']) and (b['s'] == a['s']).all(); S.append(b)
    room = sens[:, 0].astype(int) * 10 + sens[:, 1]; P = {n: {a['name']: np.asarray(Z[k, a['name']]).astype(int) for a in S} for n, k in [('Duet', 'Duet mixed'), ('network', 'Duet')] + [(x, x) for x in TRK + NET]}
    X[3 + q] = R3.table(S, P, room, True); V[3 + q] = {n: R3.agr(X[3 + q][n])[0] for n in P}; c = X[3 + q]['Duet'].sum(0)[0][:, [1, 3]].astype(int); INFO[3 + q] = dict(home=h, new=new, known=int(sum((a['y'] >= 0).sum() for a in S)), events=int(sum(len(a['t']) for a in S)), pairs=c.tolist())
    print(3 + q, h, 'known', INFO[3 + q]['known'], 'of', INFO[3 + q]['events'], 'pairs same / different <1, 1-5', c[:2].tolist(), {n: V[3 + q][n][:2].round(3).tolist() for n in ('Duet', 'network', 'Factorial semi-Markov', 'Hypothesis tracking', 'sMRT tracker', 'Link classifier')}, flush=True)
pickle.dump(dict(V=V, INFO=INFO), open(REV + 'strictrule.pkl', 'wb'))
