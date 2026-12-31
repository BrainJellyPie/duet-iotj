"""Probability that the exact layer gives to the split with a single resident, for windows of one resident and of virtual couples, before and after the further steps of further_tests.py solo.
usage: alone.py fold"""
import sys
from lab import *
f = int(sys.argv[1]); OUT = CACHE + 'extra/'; H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); r = np.random.default_rng([31, f]); W, h = [], []
while len(W) < 160:
    x = F_[f][len(W) % 10]; D = H.rec[x][r.integers(len(H.rec[x]))]; t, s, u = D[:3]
    if len(t) <= L: continue
    i = r.integers(0, len(t) - L); W.append((t[i:i + L], s[i:i + L], u[i:i + L].astype(float), np.zeros(L, np.int64), np.zeros(L, np.int16))); h.append(T.ix[x])
V1 = pack(W, h); W, hs = testset(H, F_[f], 32, 21); V2 = pack(W, [T.ix[k] for k in hs]); from scipy.stats import rankdata
def one(net, V):
    P = []; B = []
    with torch.no_grad():
        for i in range(0, len(V['h']), 32):
            q = net(feats(V, T, np.arange(i, min(i + 32, len(V['h'])))))[-1]; n = len(q[1]); y0 = np.zeros((n, L), int); P.append(-M.C.nll(*q, y0)[0].numpy()); B.append(M.C.decode_best(*q))
    return np.concatenate(P), np.concatenate(B)
for lab, w in (('before', CACHE + f'main/homes_{f}_0_Duet.pt'), ('after', OUT + f'solo_{f}.pt')):
    if not os.path.exists(w): continue
    net = M.Duet(); net.load_state_dict(torch.load(w)); net.eval(); a, ya = one(net, V1); b, yb = one(net, V2); k = rankdata(np.r_[a, b])[:len(a)].sum(); auc = (k - len(a) * (len(a) + 1) / 2) / len(a) / len(b); sh = lambda y: np.minimum(y.mean(1), 1 - y.mean(1)); print(f, lab, 'log P(one resident): one person median %.1f, two people %.1f, area under the curve %.3f' % (np.median(a), np.median(b), auc), '| most probable split: one person, windows left whole %.3f, share given away %.3f; two people left whole %.3f' % ((sh(ya) == 0).mean(), sh(ya).mean(), (sh(yb) == 0).mean()), flush=True)
