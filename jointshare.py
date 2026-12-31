"""ARI in windows of the 16 sessions by the share of joint events: none, less than a quarter, at least a quarter. usage: jointshare.py"""
import pair_agreement as R3
from lab import *
MX = pickle.load(open(CACHE + 'extra/mix_pairs.pkl', 'rb')); Pa = R3.splits('apt', 'adlmr', R3.TEST)
def win(p, y, lo, hi):
    O = []
    for i in range(len(y) - 15):
        b = y[i:i + 16]; k = b < 2; q = b[k]; s = (b == 2).mean()
        if k.sum() < 8 or q.min() == q.max() or not lo <= s <= hi: continue
        O.append(ari(p[i:i + 16][k], q))
    return O
for n, Q in [('Duet', [{a['name']: MX[s, a['name']] for a in R3.TEST} for s in range(5)])] + [(x, [Pa[x]]) for x in ('sMRT tracker', 'Factorial semi-Markov', 'Link classifier')]:
    print(n, [round(float(np.mean([np.mean(sum([win(np.asarray(P[a['name']])[a['map']].astype(int), a['raw'], *c) for a in R3.TEST], [])) for P in Q])), 3) for c in ((0, 0), (1e-9, .2499), (.25, 1))], 'windows', [len(sum([win(np.asarray(Q[0][a['name']])[a['map']].astype(int), a['raw'], *c) for a in R3.TEST], [])) for c in ((0, 0), (1e-9, .2499), (.25, 1))])
