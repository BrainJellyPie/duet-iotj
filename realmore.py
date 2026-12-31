"""Certainty, stated probabilities, and counts of the 16 sessions with the semi-Markov model in the exact layer. usage: realmore.py"""
import json
from lab import *
import classic as K, run_all_duet_experiments as RA, published as PB, realmix as RM
from care import numbers
H, tr, T, TB, V, ad, sd = RA.setup('apt', 0); p = np.random.default_rng(1).permutation(26); TE = [a for i, a in enumerate(ad) if i not in p[:10]]; CFG = setting('classic_cfg.json'); wc = pickle.load(open(CACHE + 'main/apt_whole_classic.pkl', 'rb')); MX = pickle.load(open(CACHE + 'extra/mix_pairs.pkl', 'rb')); C = M.C; R = []; B = np.zeros((2, 10, 3)); nets = [RM.load(CACHE + f'main/apt_0_{s}_Duet.pt') for s in range(5)]
for a in TE:
    m, y = a['map'], a['raw']; f = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([T.ix['adlmr']])), T); S = K.table_scores(f, TB, CFG['f_rh'], CFG['f_lag'])[0].astype(np.float64); N = len(S); Q = [(0, RM.mixed(n, a, T, 'adlmr', TB, 32), MX[s, a['name']]) for s, n in enumerate(nets)] + [(1, (S, np.full(N, CFG['f_b0']), np.zeros(N), 0.), wc['Factorial semi-Markov', a['name']])]
    for w, q, D in Q:
        Y = np.asarray(C.sample(*q, 300, 0)).astype(np.int8); D = np.asarray(D); k = np.where(a['y'] >= 0)[0]; i, j = np.triu_indices(len(k), 1); i, j = k[i], k[j]; g = a['t'][j] - a['t'][i] < 600; i, j = i[g], j[g]; pr = (Y[:, i] == Y[:, j]).mean(0); sm = a['y'][i] == a['y'][j]; b = np.minimum((pr * 10).astype(int), 9); np.add.at(B[w], (b, 0), pr); np.add.at(B[w], (b, 1), sm); np.add.at(B[w], (b, 2), 1)
        for x in range(0, len(y) - 15, 2):
            v = y[x:x + 16]; kk = v < 2; z = v[kk]
            if kk.sum() < 8 or z.min() == z.max(): continue
            gg = D[m][x:x + 16]; R.append((w, np.mean([ari(o, gg) for o in Y[:60, m][:, x:x + 16]]), ari(gg[kk].astype(int), z)))
R = np.array(R); OUT = {}; fr = np.arange(5, 101, 5)
for w, n in ((0, 'Duet'), (1, 'Factorial semi-Markov')):
    c = R[R[:, 0] == w][:, 1:]; o = np.argsort(-c[:, 0], kind='stable'); OUT[n] = [float(c[o[:max(1, int(round(len(o) * q / 100)))], 1].mean()) for q in fr]; A = B[w]; print(n, 'windows', len(c), 'most certain 10, 25, 50, 100%', [round(OUT[n][i], 3) for i in (1, 4, 9, 19)], 'stated', (A[:, 0] / A[:, 2]).round(2), 'observed', (A[:, 1] / A[:, 2]).round(2), 'mean difference %.3f' % (np.abs(A[:, 0] - A[:, 1]).sum() / A[:, 2].sum()))
OUT['x'] = fr.tolist(); json.dump(OUT, open(CACHE + 'extra/realmore.json', 'w'))
import pair_agreement as R3
room = R3.raw['sens'][:, 0]; wn = {n: {a['name']: wc[n, a['name']] for a in TE} for n in ('Factorial semi-Markov', 'Hypothesis tracking', 'sMRT tracker')}; Pa = R3.splits('apt', 'adlmr', R3.TEST); wn['Link classifier'] = Pa['Link classifier']
def joint(a, y, both):
    """counts over both residents; events that both caused are counted for both (truth) or as split"""
    rt = room[a['s']].astype(int)
    if both == 'out': k = a['y'] >= 0; return numbers(a['t'][k], rt[k], rt[k], y[k])
    return None
TR = np.array([joint(a, a['y'], 'out') for a in R3.TEST]); one = np.array([joint(a, np.zeros(len(a['t']), int), 'out') for a in R3.TEST]); du = np.mean([[joint(a, MX[s, a['name']].astype(int), 'out') for a in R3.TEST] for s in range(5)], 0)
print('joint events left out: truth', TR.mean(0).round(2), 'one', np.abs(one - TR).mean(0).round(2), 'Duet', np.mean([np.abs(np.array([joint(a, MX[s, a['name']].astype(int), 'out') for a in R3.TEST]) - TR) for s in range(5)], (0, 1)).round(2)); [print(n, np.abs(np.array([joint(a, np.asarray(w[a['name']]).astype(int), 'out') for a in R3.TEST]) - TR).mean(0).round(2)) for n, w in wn.items()]
json.dump(dict(true=TR[:, [0, 1]].tolist(), plain=one[:, [0, 1]].tolist(), duet=du[:, [0, 1]].tolist()), open(CACHE + 'extra/realcounts.json', 'w'))
