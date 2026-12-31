"""Networks of the 50 homes in their test homes: stated and observed probability that two events have the same source, certainty of a window against its ARI, four decisions, and run time of the exact layer. usage: calib.py"""
import time, json
from lab import *
H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); O = dict(bins=np.zeros((4, 3, 20)), cert=[], dec={k: [] for k in ('risk', 'best', 'vote', 'greedy')}, h=[], y=[], nll=[], evcert=[], evok=[])
LAGB = np.array([0, 60, 600, 1e9])
for f in range(5):
    net = M.Duet(); net.load_state_dict(torch.load(CACHE + f'main/homes_{f}_0_Duet.pt')); net.eval(); W, hs = testset(H, F_[f], 32, 21); V = pack(W, [T.ix[h] for h in hs]); O['h'].append(V['h'])
    with torch.no_grad():
        for i in range(0, len(V['h']), 32):
            b = feats(V, T, np.arange(i, min(i + 32, len(V['h'])))); q = net(b)[-1]; Y = V['y'][i:i + 32]; O['nll'].append(M.C.nll(*q, Y)[0].numpy() / L)
            for k in O['dec']: O['dec'][k].append(score(net.split(b, k), Y)[:, 0])
            D = net.split(b, 'risk')
            for j, S in enumerate(M.C.draw(*q, 200, 5)):
                S = np.asarray(S).astype(int); C2 = M.C.comember(S.astype(np.int8)) / 1.; C2 = C2 if C2.max() <= 1 + 1e-9 else C2 / len(S); I, J = np.triu_indices(L, 1); p = C2[I, J]; ok = Y[j][I] == Y[j][J]; t = V['t'][i + j]; lag = np.digitize(t[J] - t[I], LAGB) - 1; k = np.minimum((p * 20).astype(int), 19)
                for l in range(3): m = lag == l; O['bins'][l] += np.stack([np.bincount(k[m], p[m], 20), np.bincount(k[m], ok[m], 20), np.bincount(k[m], minlength=20)])
                O['bins'][3] += np.stack([np.bincount(k, p, 20), np.bincount(k, ok, 20), np.bincount(k, minlength=20)]); O['cert'].append(np.mean([ari(s, D[j]) for s in S[:60]]))
                g = D[j]; al = np.where((S == g).mean(1, keepdims=True) >= .5, S, 1 - S); pe_ = (al == g).mean(0); O['evcert'].append(pe_); z = g == Y[j]; O['evok'].append(z if z.mean() >= .5 else ~z)
    print(f, {k: round(float(np.concatenate(v).mean()), 4) for k, v in O['dec'].items()}, flush=True)
O = {k: (np.concatenate(v) if k in ('h', 'nll') else np.array(v) if isinstance(v, list) else {a: np.concatenate(b) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in O.items()}; r = np.random.default_rng(0); O['speed'] = []
for N in (16, 32, 64, 128, 256, 512, 1024, 2048):
    s = r.normal(size=(N, N)); b = r.normal(size=N); e = r.normal(size=N); M.C.marginals(s, b, e, 0.); n = max(3, int(2e5 / N ** 2)); t0 = time.time(); [M.C.marginals(s, b, e, 0.) for _ in range(n)]; a = (time.time() - t0) / n; t0 = time.time(); [M.C.viterbi(s, b, e, 0.) for _ in range(n)]; O['speed'].append((N, a, (time.time() - t0) / n))
O['speed'] = np.array(O['speed']); pickle.dump(O, open(CACHE + 'calib.pkl', 'wb')); b = O['bins'][3]; print('expected calibration error of same-resident pairs %.4f' % (np.abs(b[0] - b[1]).sum() / b[2].sum())); print('certainty against true ARI, Spearman', __import__('scipy.stats', fromlist=['x']).spearmanr(O['cert'], O['dec']['risk'])[0].round(3)); print(O['speed'].round(6))
