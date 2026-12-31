"""Behavior cloning in the 50 homes with the 10-s statistic averaged over the whole window, as in the training, instead of the events up to the current one. usage: cloning_check.py"""
import time
import torch.nn.functional as F
from lab import *
from scipy.stats import wilcoxon
H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); O = []; Q = []; t0 = time.time()
def run_full(s, f, y, r):
    N = y.shape[1]; h0 = s.e.a(f['a'][:, :N, 0]) + s.e.b(f['a'][:, :N, 1].clamp(max=5)) + s.e.k(f['a'][:, :N, 2]) + s.e.x(f['X'][:, :N]) + s.e.r(r[:, :N]) + s.pe[:N]; past = h0 + s.l(y); cur = h0; mask = torch.ones(N, N, dtype=torch.bool).tril(-1); mask[0, 0] = True; Z = torch.cat([f['P'][:, :N, :N], torch.stack([(y[:, None] == 0).float().expand(-1, N, -1), (y[:, None] == 1).float().expand(-1, N, -1)], -1)], -1)
    for m in s.m: B, _, D = cur.shape; q = m.q(m.n1(cur)).view(B, N, 3, m.H, D // m.H).permute(2, 0, 3, 1, 4)[0]; k, v = m.q(m.n1(past)).view(B, N, 3, m.H, D // m.H).permute(2, 0, 3, 1, 4)[1:]; b = m.b(Z).permute(0, 3, 1, 2).masked_fill(~mask, -1e9); u = m.o(F.scaled_dot_product_attention(q, k, v, attn_mask=b).transpose(1, 2).reshape(B, N, D)); cur = cur + u; cur = cur + m.f(m.n2(cur)); past = past + u; past = past + m.f(m.n2(past))
    return s.o(cur)[..., 0]
def split_full(s, f):
    a = f['a']; o = F.one_hot(a[..., 0], 10).float(); r = torch.einsum('bij,bjk->bik', f['R'], o) / (o.sum(1, keepdim=True) + 1); N = f['X'].shape[1]; B = len(f['X']); y = torch.zeros(B, N, dtype=torch.long)
    for j in range(1, N): y[:, j] = (run_full(s, f, y[:, :j + 1], r)[:, j] > 0).long()
    return y.numpy()
for f in range(5):
    net = M.make('Behavior cloning'); net.load_state_dict(torch.load(CACHE + f'main/homes_{f}_0_Behavior_cloning.pt')); net.eval(); W, hs = testset(H, F_[f], 32, 21); V = pack(W, [T.ix[h] for h in hs])
    old = np.load(CACHE + f'main/homes_{f}_0_Behavior_cloning.npz'); a = score(old['test'], V['y'])[:, 0].reshape(10, 32).mean(1); b = score(predict(lambda x: split_full(net, x), V, T), V['y'])[:, 0].reshape(10, 32).mean(1); O.append(a); Q.append(b); print(f, a.mean().round(4), b.mean().round(4), '%.0fs' % (time.time() - t0), flush=True)
O, Q = map(np.concatenate, (O, Q)); print('50 homes: statistic of the events so far %.4f, of the whole window %.4f, p %.3f' % (O.mean(), Q.mean(), wilcoxon(O, Q).pvalue)); np.savez(CACHE + 'extra/bc_window.npz', past=O, window=Q)
