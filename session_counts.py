"""Counts in the 16 sessions, with the events that both participants caused together left out, counted for both, or given to one of them. usage: session_counts.py"""
import pair_agreement as R3
from lab import *
from care import numbers
room = R3.raw['sens'][:, 0]; P = R3.splits('apt', 'adlmr', R3.TEST); du = [n for n in P if n.startswith('Duet')]
MX = pickle.load(open(CACHE + 'extra/mix_pairs.pkl', 'rb')); [P.__setitem__(f'Duet {q}', {a['name']: MX[q, a['name']].astype(int) for a in R3.TEST}) for q in range(5)]
def num(t, q, y, both=None):
    if both is not None: t = np.r_[t, t[both]]; q = np.r_[q, q[both]]; y = np.r_[np.where(both, 0, y), np.ones(both.sum(), int)]; o = np.argsort(t, kind='stable'); t, q, y = t[o], q[o], y[o]
    return numbers(t, q, q, y)
for lab in ('joint events count for both', 'joint events left out', 'joint events in the truth given to one resident (previous source)'):
    TR, ON, PR = [], [], {n: [] for n in P}
    for a in R3.TEST:
        t, q, y = a['t'], room[a['s']].astype(int), a['y'].copy(); k = np.ones(len(t), bool) if lab != 'joint events left out' else y >= 0
        if lab.startswith('joint events in'):
            for i in range(len(y)):
                if y[i] < 0: y[i] = y[i - 1] if i else 0
        TR.append(num(t[k], q[k], y[k], (y < 0)[k] if lab == 'joint events count for both' else None)); ON.append(num(t[k], q[k], np.zeros(k.sum(), int))); [PR[n].append(num(t[k], q[k], P[n][a['name']][k])) for n in P]
    TR, ON = map(np.array, (TR, ON)); e = lambda X: np.nanmean(np.abs(np.array(X) - TR), 0)[[0, 1, 3, 4]].round(2); b = lambda X: np.nanmean(np.array(X) - TR, 0)[[0, 1, 3, 4]].round(2)
    print('\n' + lab, '| moves, kitchen visits, minutes together, pace; truth', np.nanmean(TR, 0)[[0, 1, 3, 4]].round(2)); print('one resident', e(ON), 'bias', b(ON)); print('Duet', np.mean([e(PR[n]) for n in du], 0).round(2), 'bias', np.mean([b(PR[n]) for n in du], 0).round(2)); [print(n, e(PR[n]), 'bias', b(PR[n])) for n in P if n not in du]
print('share of joint events after merging %.3f' % np.mean([(a['y'] < 0).mean() for a in R3.TEST]))
