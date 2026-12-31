"""Recordings of real people: rows of Tables II, S-X to S-XIII, S-XV, S-XVII, and S-XVIII (cache/tables/) and the numbers of Figure 5. The units are 16 sessions and 12 households.
usage: realeval.py  (after realmix.py, realmore.py, variety.py, and further_tests.py labels)"""
import json, pickle
from lab import *
import pair_agreement as R3, published as PB, couples2 as C2
from scipy.stats import wilcoxon
MAIN = CACHE + 'main/'; REV = CACHE + 'extra/'; TEX = CACHE + 'tables/'; os.makedirs(TEX, exist_ok=True); r = np.random.default_rng(0); OUT = {}
NAME = {'Duet': 'Duet', 'network': 'Duet without semi-Markov model', 'Hypothesis tracking': 'Hypothesis tracker', 'Factorial semi-Markov': 'Factorial model', 'Markov, greedy': 'Greedy tracker', 'Nearest sensor': 'Nearest sensor', 'sMRT tracker': 'sMRT', 'Behavior cloning': 'Behavior cloning', 'Link classifier': 'Link classifier', 'Graph Transformer': 'Pair Transformer', 'Deep clustering': 'Deep clustering', 'Conv-TasNet': 'Conv-TasNet', 'DPRNN': 'DPRNN', 'TF-GridNet': 'TF-GridNet'}
TRK = ['Hypothesis tracking', 'Factorial semi-Markov', 'Markov, greedy', 'Nearest sensor', 'sMRT tracker']; NET = ['Behavior cloning', 'Link classifier', 'Graph Transformer', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet']; R3.NET[:] = NET
m = lambda v, d=3: ('$-$' if round(v, d) < 0 else '') + f'{abs(v):.{d}f}'; br = lambda lo, hi, d=3: f'[{m(lo, d)}, {m(hi, d)}]'
def ci(x, n=10000): x = np.asarray(x, float); return np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])
def holm(p): p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); k = 0; [q.__setitem__(j, (k := max(k, min(1., p[j] * (len(p) - i))))) for i, j in enumerate(o)]; return q
# ---- real pairs
A_ = R3.TEST; DV = [a for a in R3.A if a['name'] in R3.DEV]; MX = pickle.load(open(REV + 'mix_pairs.pkl', 'rb')); full = lambda q, a: np.r_[PB.local(np.asarray(q)[a['map']].astype(int), a['raw'], 16), PB.protocol(np.asarray(q)[a['map']].astype(int), a['raw'])[0]]
Pa = R3.splits('apt', 'adlmr', A_); du = [n for n in Pa if n.startswith('Duet')]; S = {n: np.array([full(Pa[n][a['name']], a) for a in A_]) for n in Pa}; S['network'] = np.mean([S.pop(n) for n in du], 0); five = [np.array([full(MX[s, a['name']], a) for a in A_]) for s in range(5)]; S['Duet'] = np.mean(five, 0); S['homes'] = np.mean([[full(MX[f'homes {f}', a['name']], a) for a in A_] for f in range(5)], 0); oh = [np.load(MAIN + f'homes_{f}_0_Duet.npz') for f in range(5)]; S['homes network'] = np.mean([[full(z[f'adlmr_{a["name"]}_whole'], a) for a in A_] for z in oh], 0)
pp = dict(zip(TRK + NET, holm([wilcoxon(S['Duet'][:, 2] - S[n][:, 2]).pvalue for n in TRK + NET]))); OUT['pairs p'] = {n: round(float(p), 4) for n, p in pp.items()}; OUT['pairs noninferior .05'] = {n: float(wilcoxon(S['Duet'][:, 2] - S[n][:, 2] + .05, alternative='greater').pvalue) for n in ('sMRT tracker', 'Factorial semi-Markov')}; OUT['pairs'] = {n: S[n].mean(0).round(3).tolist() for n in S}; OUT['pairs five'] = [round(float(x[:, 2].mean()), 3) for x in five]; OUT['pairs development'] = {'Duet': np.mean([[full(MX[s, a['name']], a)[2] for a in DV] for s in range(5)]).round(3)}
# window length
def longer(P, w): return np.mean([PB.local(np.asarray(P[a['name']])[a['map']].astype(int), a['raw'], w)[2] for a in A_])
OUT['by window'] = {n: [round(float(np.mean([longer({a['name']: MX[s, a['name']] for a in A_}, w) for s in range(5)]) if n == 'Duet' else longer(Pa[n], w)), 3) for w in (16, 32, 64, 128)] for n in ('Duet', 'sMRT tracker', 'Factorial semi-Markov', 'Link classifier')}
# ---- households: agreement for pairs of events in different rooms, less than 1 min, 1-5 min, 5-20 min
V = {}; NOTE = {}
P1 = R3.splits('sdw', 'sdhar', R3.TD); d1 = [n for n in P1 if n.startswith('Duet')]; M1 = pickle.load(open(REV + 'mix_h1.pkl', 'rb')); T1 = R3.table(R3.TD, {**P1, **{f'mix {s}': {a['name']: M1[s, a['name']].astype(int) for a in R3.TD} for s in range(5)}, **{f'mix homes {f}': {a['name']: M1[f'homes {f}', a['name']].astype(int) for a in R3.TD} for f in range(5)}, **{f'net homes {f}': {a['name']: oh[f][f'sdhar_{a["name"]}_whole'].astype(int) for a in R3.TD} for f in range(5)}}, R3.sds[:, 0]); g = lambda ks, w=0: np.mean([R3.agr(T1[k])[w] for k in ks], 0)
H1 = {'Duet': [f'mix {s}' for s in range(5)], 'network': d1, 'no replay': [f'mix homes {f}' for f in range(5)], 'network, no replay': [f'net homes {f}' for f in range(5)]}; H1.update({n: [n] for n in TRK + NET}); V[1] = {n: g(k) for n, k in H1.items()}; A1 = {n: g(k, 1) for n, k in H1.items()}; NOTE[1] = (39, len(R3.sds)); k_ = len(R3.TD); i = r.integers(0, k_, (3000, k_)); boot = lambda ks: np.mean([[R3.agr(T1[k][j])[0] for j in i] for k in ks], 0); BD = boot(H1['Duet']); OUT['H1'] = {n: V[1][n].round(3).tolist() for n in V[1]}; OUT['H1 Duet ci'] = np.percentile(BD, [2.5, 97.5], axis=0).round(3).tolist(); OUT['H1 difference'] = {n: [(V[1]['Duet'] - V[1][n]).round(3).tolist(), np.percentile(BD - boot(H1[n]), [2.5, 97.5], axis=0).round(3).tolist()] for n in H1 if n != 'Duet'}
O = pickle.load(open(CACHE + 'couples2_tulum_0.pkl', 'rb')); M2 = pickle.load(open(REV + 'mix_h2.pkl', 'rb')); D2, sens = C2.days_wide('tulum'); nm = list(dict.fromkeys(k[0] for k in O)); D2 = [a for a in D2 if all((n, a['name']) in O for n in nm) and (a['y'] == 0).any() and (a['y'] == 1).any()]; Q = {n: {a['name']: O[n, a['name']].astype(int) for a in D2} for n in nm}; Q['network'] = Q['Duet']; Q['Duet'] = {a['name']: M2[a['name']].astype(int) for a in D2}; T2 = R3.table(D2, Q, sens[:, 0].astype(int) * 10 + sens[:, 1], True); sens2 = sens; V[2] = {n: R3.agr(T2[n])[0] for n in T2}; A2 = {n: R3.agr(T2[n])[1] for n in T2}; NOTE[2] = (len(D2), len(sens)); OUT['H2'] = {n: v.round(3).tolist() for n, v in V[2].items()}
TEN = ['hh107', 'hh121', 'rw104', 'rw110', 'tm004', 'ihs06', 'ihs08', 'ihs09', 'mn50', 'mn83']; AT = {}; CNT = {}
def tab(E, sens, Z): room = sens[:, 0].astype(int) * 10 + sens[:, 1]; return R3.table(E, {n: {a['name']: np.asarray(Z[k, a['name']]).astype(int) for a in E} for n, k in [('Duet', 'Duet mixed'), ('network', 'Duet')] + [(x, x) for x in TRK + NET]}, room, True)
for q, h in enumerate(TEN):
    f = REV + f'mix_new_{h}.pkl'; new = os.path.exists(f); Z = pickle.load(open(f if new else REV + f'household_{h}.pkl', 'rb'))
    if not new: Z.update({k: v for k, v in pickle.load(open(REV + f'mix_old_{h}.pkl', 'rb')).items() if k[0] == 'Duet mixed'})
    E, sens = Z['data']; X = tab(E, sens, Z); V[3 + q] = {n: R3.agr(X[n])[0] for n in X}; AT[3 + q] = {n: R3.agr(X[n])[1] for n in X}; c = X['Duet'].sum(0)[0][:, [1, 3]].astype(int); CNT[3 + q] = (h, len(E), 'not scored before' if new else 'scored before', len(sens), int(sum(len(a['t']) for a in E)), int(sum((a['y'] >= 0).sum() for a in E)), c.tolist()); NOTE[3 + q] = (len(E), len(sens))
HH = sorted(V); ALL = ['Duet', 'network'] + TRK + NET; W = {n: np.array([V[h][n][:2] for h in HH]) for n in ALL}; OUT['counts'] = CNT; RES = {}
for v, t in ((0, '<1'), (1, '1-5')):
    ps = dict(zip(TRK + NET, holm([wilcoxon(W['Duet'][:, v], W[n][:, v]).pvalue for n in TRK + NET])))
    for n in ALL: d = W['Duet'][:, v] - W[n][:, v]; RES[t, n] = (W[n][:, v].mean(), ci(W[n][:, v]), d.mean(), ci(d), int((d > 0).sum()), ps.get(n, wilcoxon(d).pvalue if n == 'network' else np.nan))
    print('\nTWELVE HOUSEHOLDS', t); [print('  %-34s %.3f %s  Duet minus %.3f %s better in %d p %.4f' % (NAME[n], *[x if not isinstance(x, np.ndarray) else x.round(3) for x in RES[t, n]]), W[n][:, v].round(2).tolist()) for n in sorted(ALL, key=lambda n: -W[n][:, v].mean())]
for v, t in ((0, '<1'), (1, '1-5')): x = np.array([V[h]['Duet'][v] - V[h]['Factorial semi-Markov'][v] for h in HH if h > 2]); print('ten homes', t, 'Duet %.3f factorial %.3f' % tuple(np.mean([V[h][n][v] for h in HH if h > 2]) for n in ('Duet', 'Factorial semi-Markov')), x.mean().round(3), ci(x).round(3), (x > 0).sum())
pickle.dump(dict(V=V, W=W, RES=RES, CNT=CNT, S=S, pp=pp, A1=A1, A2=A2, AT=AT, five=five, NOTE=NOTE), open(REV + 'realeval.pkl', 'wb')); [print(k, v) for k, v in OUT.items()]

# ---- LaTeX
hom = {}
for n in ['Duet'] + TRK + NET: z = [np.load(MAIN + f'homes_{f}_0_{n}.npz'.replace(' ', '_')) for f in range(5)]; hom[n] = np.concatenate([score(q['test'], q['y'])[:, 0].reshape(10, 32).mean(1) for q in z])
ph = dict(zip(TRK + NET, holm([wilcoxon(hom['Duet'] - hom[n]).pvalue for n in TRK + NET]))); print('largest Holm p, 50 homes', max(ph.values())); r = np.random.default_rng(0); L_ = []
for n in TRK + NET:
    d = hom['Duet'] - hom[n]; e = S['Duet'][:, 2] - S[n][:, 2]; q = [f'{m(d.mean())} {br(*ci(d))} & {(d > 0).sum()}', f'{m(e.mean())} {br(*ci(e))}{"$^{a}$" if pp[n] < .05 else ""} & {(e > 0).sum()}']
    for v, t in ((0, '<1'), (1, '1-5')): x = RES[t, n]; q.append(f'{m(x[2])} {br(*x[3])}{"$^{a}$" if x[5] < .05 else ""} & {x[4]}')
    L_.append(f'{NAME[n]} & ' + ' & '.join(q) + r'\\' + (r'\addlinespace[2pt]' if n == TRK[-1] else ''))
open(TEX + 'table2.tex', 'w').write('\n'.join(L_))
row = lambda t, X: f'{t} & {m(X[:, 2].mean())} {br(*ci(X[:, 2]))} & {m(X[:, 0].mean())} & {m(X[:, 1].mean())}' + r'\\'; o = sorted(TRK + NET, key=lambda n: -S[n][:, 2].mean()); OR = np.array([full(np.zeros(len(a['t']), int), a) for a in A_])
open(TEX + 's_pairs.tex', 'w').write('\n'.join([row('Duet', S['Duet']), row(r'\quad without semi-Markov model', S['network']), row(r'\quad networks of the 50 homes', S['homes'])] + [row(NAME[n], S[n]) for n in o] + [f'One resident & 0.000 & {m(OR[:, 0].mean())} & {m(OR[:, 1].mean())}' + r'\\'])); print('one resident, published score', OR[:, 3].mean().round(3), 'Duet', S['Duet'][:, 3].mean().round(3))
LAB = pickle.load(open(REV + 'labels_only.pkl', 'rb')); TL = R3.table(R3.TD, {f'l{s}': {a['name']: LAB['sdhar', s, a['name']].astype(int) for a in R3.TD} for s in (0, 1, 2)}, R3.sds[:, 0]); lb = np.mean([R3.agr(TL[k])[0] for k in TL], 0)
ten = lambda n, X=None, w=2: np.mean([(X or V)[h][n][:w] for h in HH if h > 2], 0); f3 = lambda x: ' & '.join(m(v) for v in x); o = sorted(TRK + NET, key=lambda n: -np.mean(W[n]))
L_ = [f'Duet & {f3(V[1]["Duet"])} & {f3(V[2]["Duet"])} & {f3(ten("Duet"))}' + r'\\', r'\quad without semi-Markov model & ' + f'{f3(V[1]["network"])} & {f3(V[2]["network"])} & {f3(ten("network"))}' + r'\\', r'\quad without replay & ' + f'{f3(V[1]["no replay"])}' + r' & & & & &\\', r'\quad trained with labels & ' + f'{f3(lb)}' + r' & & & & &\\'] + [f'{NAME[n]} & {f3(V[1][n])} & {f3(V[2][n])} & {f3(ten(n))}' + r'\\' for n in o] + ['Room alone & ' + ' & '.join(['0.500'] * 8) + r'\\']
open(TEX + 's_house.tex', 'w').write('\n'.join(L_))
def rule(E, room, grouped=True):
    """same room, same resident; different room, different resident: agreement over all pairs"""
    X = np.zeros((3, 4))
    for a in E:
        k = np.where(a['y'] >= 0)[0]; y, t, rm = a['y'][k], a['t'][k], room[a['s'][k]]; i, j = np.triu_indices(len(k), 1); m0 = a['g'][k][i] == a['g'][k][j] if grouped else np.ones(len(i), bool); b = np.digitize(t[j] - t[i], R3.BIN) - 1; m0 &= b < 3; i, j, b = i[m0], j[m0], b[m0]; same = y[i] == y[j]; ok = (rm[i] == rm[j]) == same
        for v in range(3): q = b == v; X[v] += [ok[q & same].sum(), (q & same).sum(), ok[q & ~same].sum(), (q & ~same).sum()]
    return (X[:, 0] / np.maximum(X[:, 1], 1) + X[:, 2] / np.maximum(X[:, 3], 1)) / 2
RT = []
for h in TEN: f = REV + f'mix_new_{h}.pkl'; E_, se = pickle.load(open(f if os.path.exists(f) else REV + f'household_{h}.pkl', 'rb'))['data']; RT.append(rule(E_, se[:, 0].astype(int) * 10 + se[:, 1])[:2])
RR = f"Room alone & {f3(rule(R3.TD, R3.sds[:, 0], False))} & {f3(rule(D2, sens2[:, 0].astype(int) * 10 + sens2[:, 1]))} & {f3(np.mean(RT, 0))}" + r'\\'
o2 = sorted(TRK + NET, key=lambda n: -(A1[n].mean() + A2[n].mean()))
open(TEX + 's_house_all.tex', 'w').write('\n'.join([f'{NAME[n]} & {f3(A1[n])} & {f3(A2[n])} & {f3(ten(n, AT))}' + r'\\' for n in ['Duet'] + o2] + [RR]))
open(TEX + 's_ten.tex', 'w').write('\n'.join(f'{h} & {CNT[h][0]} & {CNT[h][1]}{"" if "not" in CNT[h][2] else "$^{a}$"} & {CNT[h][3]} & {CNT[h][4]:,} & {CNT[h][5]:,} & {sum(c[0] for c in CNT[h][6][:2]):,} / {sum(c[1] for c in CNT[h][6][:2]):,}'.replace(',', r'\,') + r'\\' for h in range(3, 13)))
KEY = ['Duet', 'network', 'Factorial semi-Markov', 'sMRT tracker', 'Hypothesis tracking', 'Link classifier']
open(TEX + 's_twelve.tex', 'w').write('\n'.join(f'{h} & ' + ' & '.join(m(V[h][n][0], 3) for n in KEY) + ' & ' + ' & '.join(m(V[h][n][1], 3) for n in KEY) + r'\\' for h in HH) + r'\addlinespace[2pt]' + '\n' + 'Mean & ' + ' & '.join(m(W[n][:, 0].mean(), 3) for n in KEY) + ' & ' + ' & '.join(m(W[n][:, 1].mean(), 3) for n in KEY) + r'\\')
# ---- figure 5
var = json.load(open(REV + 'variety.json')); cert = json.load(open(REV + 'realmore.json')); g_ = np.random.default_rng(3); ms = sorted(['Duet'] + TRK + NET, key=lambda n: -S[n][:, 2].mean()); mh = sorted(['Duet'] + TRK + NET, key=lambda n: -W[n][:, 0].mean())
d = dict(house=dict(order=HH, value={n: W[n].tolist() for n in ['Duet'] + TRK + NET}), mean=dict(methods=mh, mean={n: W[n].mean(0).tolist() for n in mh}, ci={n: [ci(W[n][:, 0]).tolist(), ci(W[n][:, 1]).tolist()] for n in mh}), sessions=dict(methods=ms, score={n: S[n][:, 2].tolist() for n in ms}, ci={n: ci(S[n][:, 2]).tolist() for n in ms}, jitter={n: g_.uniform(-.24, .24, 16).tolist() for n in ms}), certain=cert, variety=dict(names=['1', '1', '5', '15', '53'], mean=[float(np.mean(var[k])) for k in ('labels', '1', '5', '15', '53')], ci=[ci(var[k]).tolist() for k in ('labels', '1', '5', '15', '53')]))
json.dump(d, open(REV + 'fig5_part.json', 'w')); print('written')
