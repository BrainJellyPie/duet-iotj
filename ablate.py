"""Duet without one of its parts, on the same groups of homes, windows, seed, and number of steps as the main comparison.
usage: ablate.py fold steps 'variant1;variant2;...'
variants: no rhythm (without the succession statistics), no pair features, no ON time, link by link (each event selects its predecessor with a softmax; same decision), no overlap (couples made by sorting two days, no event is masked), homes 5, homes 15"""
import sys, time, os
from lab import *
fold, steps = int(sys.argv[1]), int(sys.argv[2]); OUT = CACHE + 'main/'; H = load_homes(); d, F_ = split_homes(H.names); te = F_[fold]; tr = d + [h for i, f in enumerate(F_) if i != fold for h in f]; T = tables(H, H.names); W, hs = testset(H, te, 32, 21); V = pack(W, [T.ix[h] for h in hs]); P0 = None


def sorted_logs(self, h, r, shift=5400., other=None):
    """couple without the OR: the events of both days are kept and sorted"""
    D = self.rec[h]; a, b = r.choice(len(D), 2, False); A, B = D[a], D[b]; q = r.uniform(-shift, shift); t = np.r_[A[0], B[0] + q]; s = np.r_[A[1], B[1]].astype(np.int64); u = np.r_[A[2], B[2]]; y = np.r_[np.zeros(len(A[0])), np.ones(len(B[0]))].astype(np.int8); o = np.argsort(t, kind='stable'); return t[o], s[o], u[o].astype(float), y[o], np.zeros(len(t), np.int16)


for v in sys.argv[3].split(';'):
    f_ = OUT + f'abl_{fold}_{v}.npz'.replace(' ', '_')
    if os.path.exists(f_): continue
    t0 = time.time(); kw = {'no rhythm': dict(rhythm=False), 'no pair features': dict(pairs=False), 'no ON time': dict(off=False)}.get(v, {}); P = None
    if v == 'no overlap':
        keep = Homes.couple; Homes.couple = sorted_logs; P = pool(H, tr, steps * 16, 7 + fold, T); Homes.couple = keep
    elif v.startswith('homes'): k = int(v.split()[1]); P = pool(H, [tr[i] for i in np.random.default_rng(5).permutation(len(tr))[:k]], steps * 16, 7 + fold, T)
    else: P0 = pool(H, tr, steps * 16, 7 + fold, T) if P0 is None else P0; P = P0
    torch.manual_seed(0); net = (M.ByLink if v == 'link by link' else M.Duet)(**kw); fit(net, P, T, steps, lr=2e-3, seed=0); torch.save(net.state_dict(), f_[:-4] + '.pt'); Q = predict(net.split, V, T); np.savez_compressed(f_, test=Q.astype(np.int8), y=V['y'], h=V['h']); print('%-18s ARI %.4f  %.0fs' % (v, score(Q, V['y'])[:, 0].mean(), time.time() - t0), flush=True)
