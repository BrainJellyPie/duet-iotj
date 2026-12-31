"""Counts that do not need an identity, taken in the windows of the 50 homes for both residents together:
moves   - changes of the room between consecutive events of the same resident
visits  - stays in the kitchen / in the bathroom (a stay ends when its resident is seen elsewhere or after 15 min without an own event)
joint   - minutes in which both residents are active (periods of 5 min with events of both)
walk    - median time of a move that takes less than 1 min
Compared with the true counts of the virtual couples and with the log read as one resident. usage: care.py"""
import json
from lab import *
H = load_homes(); d, F_ = split_homes(H.names); METHODS = ['One resident', 'Duet', 'Link classifier', 'Behavior cloning', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet', 'Hypothesis tracking', 'Factorial semi-Markov', 'Markov, greedy', 'sMRT tracker', 'Nearest sensor']; NAMES = ['room changes', 'kitchen visits', 'bathroom visits', 'both active (min)', 'time of a move (s)']


def numbers(t, room, rt, y):
    o = np.zeros(4); w = []
    for v in np.unique(y):
        k = y == v; a, r, q = t[k], room[k], rt[k]
        if len(a) < 2: continue
        ch = r[1:] != r[:-1]; g = np.diff(a); o[0] += ch.sum(); new = np.r_[True, ch | (g > 900)]; o[1] += (new & (q == 2)).sum(); o[2] += (new & (q == 0)).sum(); w += list(g[ch & (g < 60)])
    b = ((t - t[0]) // 300).astype(int); both = np.zeros(b[-1] + 1, int); [both.__setitem__(np.unique(b[y == v]), both[np.unique(b[y == v])] + 1) for v in np.unique(y)]; o[3] = (both == 2).sum() * 5; return np.r_[o, np.median(w) if len(w) else np.nan]


if __name__ == '__main__':
    O = {m: [] for m in METHODS}; TR = []; hh = []; dur = []
    for f in range(5):
        Z = {m: np.load(CACHE + f'main/homes_{f}_0_{m}.npz'.replace(' ', '_')) for m in METHODS}; W, hs = testset(H, F_[f], 32, 21)
        for i, ((t, s, u, y, o), h) in enumerate(zip(W, hs)):
            a = H.sens[h][s]; room = a[:, 0].astype(int) * 100 + a[:, 1]; rt = a[:, 0].astype(int); TR.append(numbers(t, room, rt, y)); hh.append(h); dur.append((t[-1] - t[0]) / 60); [O[m].append(numbers(t, room, rt, Z[m]['test'][i].astype(int))) for m in METHODS]
    O = {m: np.array(v) for m, v in O.items()}; TR = np.array(TR); hh = np.array(hh); pickle.dump(dict(pred=O, true=TR, home=hh, minutes=np.array(dur), names=NAMES), open(CACHE + 'care.pkl', 'wb')); print('truth per window', np.nanmean(TR, 0).round(2))
    for m in METHODS:
        e = np.array([np.nanmean(np.abs(O[m] - TR)[hh == h], 0) for h in np.unique(hh)]); b = np.array([np.nanmean((O[m] - TR)[hh == h], 0) for h in np.unique(hh)]); print('%-22s' % m, 'mean error', np.nanmean(e, 0).round(2), 'bias', np.nanmean(b, 0).round(2))
