"""Agreement for pairs of events in different rooms: did one person walk from one room to the other, or were two people in them? A rule that knows only the rooms has an agreement of 0.5.
usage: pair_agreement.py  (network without the semi-Markov model and all other methods, sessions and households 1 and 2)"""
import pickle, glob
from lab import *
import real as RL
MAIN = CACHE + 'main/'; r = np.random.default_rng(0); raw, _ = load_apartment(); A = RL.adlmr(raw); Q, sds = RL.sdhar(raw); p = np.random.default_rng(1).permutation(26); DEV = {A[i]['name'] for i in p[:10]}; TEST = [a for a in A if a['name'] not in DEV]; TD = [a for i, a in enumerate(Q) if i % 3]
BIN = np.array([0, 60, 300, 1200]); NET = ['Link classifier', 'Behavior cloning', 'Deep clustering', 'Conv-TasNet', 'DPRNN']; TRK = ['sMRT tracker', 'Factorial semi-Markov', 'Hypothesis tracking', 'Markov, greedy', 'Nearest sensor']


def table(S, P, room, group=None):
    """P[name][unit] -> split. returns for every unit: per lag bin (same person: right, all; two people: right, all), for pairs in different rooms and for all pairs"""
    O = {n: [] for n in P}
    for a in S:
        k = np.where(a['y'] >= 0)[0]; y, t, rm = a['y'][k], a['t'][k], room[a['s'][k]]; i, j = np.triu_indices(len(k), 1); m0 = np.ones(len(i), bool) if group is None else a['g'][k][i] == a['g'][k][j]; b = np.digitize(t[j] - t[i], BIN) - 1; m0 &= b < 3; i, j, b = i[m0], j[m0], b[m0]; same = y[i] == y[j]; far = rm[i] != rm[j]
        for n in P:
            q = P[n][a['name']][k]; ok = (q[i] == q[j]) == same; o = np.zeros((2, 3, 4))
            for w, m1 in enumerate((far, np.ones(len(i), bool))):
                for v in range(3): m = m1 & (b == v); o[w, v] = [ok[m & same].sum(), (m & same).sum(), ok[m & ~same].sum(), (m & ~same).sum()]
            O[n].append(o)
    return {n: np.array(v) for n, v in O.items()}


def agr(X): X = X.sum(0); return (X[..., 0] / np.maximum(X[..., 1], 1) + X[..., 2] / np.maximum(X[..., 3], 1)) / 2


def show(title, O, ref):
    print('\n' + title); X = next(iter(O.values())); print('pairs (same person, two people) in different rooms', X[:, 0][..., [1, 3]].sum(0).astype(int).tolist(), 'all', X[:, 1][..., [1, 3]].sum(0).astype(int).tolist()); i = r.integers(0, len(X), (3000, len(X))); base = np.mean([agr(O[k]) for k in ref], 0); B0 = np.mean([[agr(O[k][q]) for q in i] for k in ref], 0)
    print('%-24s' % 'Duet, mean of trainings', 'different rooms', base[0].round(3), 'all pairs', base[1].round(3), 'low', np.percentile(B0[:, 0], 2.5, axis=0).round(3), 'high', np.percentile(B0[:, 0], 97.5, axis=0).round(3))
    for n in O:
        z = agr(O[n]); line = '%-24s different rooms %s all pairs %s' % (n, z[0].round(3), z[1].round(3))
        if n not in ref: d = B0 - np.array([agr(O[n][q]) for q in i]); line += ' | Duet minus: %s low %s high %s' % ((base - z)[0].round(3), np.percentile(d[:, 0], 2.5, axis=0).round(3), np.percentile(d[:, 0], 97.5, axis=0).round(3))
        print(line)


def splits(reg, key, S):
    wc = pickle.load(open(MAIN + f'{reg}_whole_classic.pkl', 'rb')); P = {}
    for s in range(6):
        f = MAIN + f'{reg}_0_{s}_Duet.npz'
        if os.path.exists(f): z = np.load(f); P[f'Duet {s}'] = {a['name']: z[f'{key}_{a["name"]}_whole'].astype(int) for a in S}
    for n in TRK: P[n] = {a['name']: wc[n, a['name']].astype(int) for a in S}
    for n in NET: z = np.load(MAIN + f'{reg}_0_0_{n}.npz'.replace(' ', '_')); P[n] = {a['name']: z[f'{key}_{a["name"]}'].astype(int) for a in S}
    return P


if __name__ == '__main__':
    P = splits('apt', 'adlmr', TEST); show('16 SESSIONS', table(TEST, P, raw['sens'][:, 0]), [k for k in P if k.startswith('Duet')])
    P = splits('sdw', 'sdhar', TD); show('HOUSEHOLD 1, 39 days', table(TD, P, sds[:, 0]), [k for k in P if k.startswith('Duet')])
    import couples2 as C2
    for home, title in (('tulum', 'HOUSEHOLD 2'),):
        f = CACHE + f'couples2_{home}_0.pkl'
        if not os.path.exists(f): continue
        O = pickle.load(open(f, 'rb')); names = list(dict.fromkeys(k[0] for k in O))
        for lab, get in (('activities in two rooms', C2.days), ('closed room', C2.days_wide)):
            D, sens = get(home); D = [a for a in D if all((n, a['name']) in O for n in names) and (a['y'] == 0).any() and (a['y'] == 1).any()]; P = {n: {a['name']: O[n, a['name']].astype(int) for a in D} for n in names}; T_ = table(D, P, sens[:, 0] * 10 + sens[:, 1], True); show(f'{title}, sources from {lab}, {len(D)} days', T_, ['Duet']); pickle.dump(T_, open(CACHE + f'extra/{home}_{lab.split()[0]}.pkl', 'wb'))
