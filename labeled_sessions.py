"""Network of Duet trained from random weights on the ten labeled development sessions, scored in the 16 test sessions. No virtual couple is used. usage: labeled_sessions.py"""
from lab import *
N0 = 96


def fill(y):
    y = y.copy()
    for i in range(len(y)):
        if y[i] < 0: y[i] = y[i - 1] if i else 0
    return y


def couples(S, n, r, T):
    W = []
    for _ in range(n): a = S[r.integers(len(S))]; i = r.integers(0, len(a['t']) - N0 + 1); W.append((a['t'][i:i + N0], a['s'][i:i + N0], a['u'][i:i + N0], fill(a['y'])[i:i + N0], np.zeros(N0, np.int16)))
    return pack(W, [T.ix['adlmr']] * n)


if __name__ == '__main__':
    import run_all_duet_experiments as RA, published as PB
    H, tr, T, TB, V, ad, sd = RA.setup('apt', 0); p = np.random.default_rng(1).permutation(26); DEV = [ad[i] for i in p[:10]]; TEST = [ad[i] for i in p[10:]]; O = {}
    for s in (0, 1, 2):
        P = couples([DEV[i] for i in np.random.default_rng([4, s]).permutation(10)], 200 * 16, np.random.default_rng([5, s, 10]), T); torch.manual_seed(s); net = M.Duet(); fit(net, P, T, 200, lr=2e-3, seed=s)
        for a in TEST:
            f = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], h=np.array([T.ix['adlmr']])), T)
            with torch.no_grad(): O[s, a['name']] = M.C.decode_risk(*net(f)[-1], n=400)[0].astype(np.int8)
        print('training', s, 'ARI in windows of 16 events %.3f' % np.mean([PB.local(O[s, a['name']][a['map']].astype(int), a['raw'], 16)[2] for a in TEST]), flush=True)
    os.makedirs(CACHE + 'extra', exist_ok=True); pickle.dump(O, open(CACHE + 'extra/labeled_sessions.pkl', 'wb'))
