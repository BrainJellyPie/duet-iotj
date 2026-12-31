"""Duet and every compared network. All of them read the same event tokens; the networks that can use pairs of events also get the same pair features."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import chains as C
from data import NP

D0 = 64


class Tokens(nn.Module):
    def __init__(s, D=D0): super().__init__(); s.a = nn.Embedding(10, D); s.b = nn.Embedding(6, D); s.k = nn.Embedding(3, D); s.x = nn.Linear(5, D); s.r = nn.Linear(10, D)
    def forward(s, f):
        a = f['a']; o = F.one_hot(a[..., 0], 10).float(); r = torch.einsum('bij,bjk->bik', f['R'], o) / (o.sum(1, keepdim=True) + 1)       # how the rooms seen in this window relate to this sensor
        return s.a(a[..., 0]) + s.b(a[..., 1].clamp(max=5)) + s.k(a[..., 2]) + s.x(f['X']) + s.r(r)


class BiasAttn(nn.Module):
    """self-attention whose weights also look at the pair features"""
    def __init__(s, D, H=4, np_=NP): super().__init__(); s.H = H; s.q = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D); s.b = nn.Linear(np_, H); s.n1 = nn.LayerNorm(D); s.n2 = nn.LayerNorm(D); s.f = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
    def forward(s, h, P, mask=None):
        B, N, D = h.shape; q, k, v = s.q(s.n1(h)).view(B, N, 3, s.H, D // s.H).permute(2, 0, 3, 1, 4); m = s.b(P).permute(0, 3, 1, 2)
        if mask is not None: m = m.masked_fill(~mask, -1e9)
        h = h + s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=m).transpose(1, 2).reshape(B, N, D)); return h + s.f(s.n2(h))


class Rnn(nn.Module):
    def __init__(s, D): super().__init__(); s.n = nn.LayerNorm(D); s.g = nn.GRU(D, D // 2, batch_first=True, bidirectional=True)
    def forward(s, h): return h + s.g(s.n(h))[0]


class LinkHead(nn.Module):
    """s(i -> j), start and end scores"""
    def __init__(s, D, K=48, extra=0): super().__init__(); s.i = nn.Linear(D, K); s.j = nn.Linear(D, K, bias=False); s.rt = nn.Embedding(100, K); s.f = nn.Linear(NP + extra, K, bias=False); s.p = nn.Sequential(nn.GELU(), nn.Linear(K, 32), nn.GELU(), nn.Linear(32, 1)); s.b = nn.Linear(D, 1); s.e = nn.Linear(D, 1); s.e0 = nn.Linear(D, 1)
    def forward(s, h, f, X=None):
        B, N, _ = h.shape; I, J = torch.triu_indices(N, N, 1); t = f['a'][..., 0]; p = f['P'][:, I, J]; p = p if X is None else torch.cat([p, X[:, I, J]], -1)
        z = s.f(p) + s.i(h)[:, I] + s.j(h)[:, J] + s.rt(t[:, I] * 10 + t[:, J]); S = h.new_zeros(B, N * N).index_copy(1, I * N + J, s.p(z)[..., 0]).view(B, N, N); return S, s.b(h)[..., 0], s.e(h)[..., 0], s.e0(h.mean(1))[:, 0]


class Duet(nn.Module):
    """tokens -> context -> link scores -> exact layer. rhythm, pairs, ends and off switch the succession statistic, the pair features, the scores of the last events and the ON time off"""
    def __init__(s, D=D0, rhythm=True, pairs=True, ends=True, off=True): super().__init__(); s.tok = Tokens(D); s.r1 = Rnn(D); s.t = BiasAttn(D); s.r2 = Rnn(D); s.h1 = LinkHead(D); s.fl = dict(rhythm=rhythm, pairs=pairs, ends=ends, off=off)
    def mask(s, f):
        if all(s.fl[k] for k in ('rhythm', 'pairs', 'off')): return f
        f = dict(f); P = f['P'].clone(); X = f['X']
        if not s.fl['rhythm']: P[..., 10:15] = 0; f['R'] = f['R'] * 0
        if not s.fl['off']: P[..., 3:5] = 0; X = X.clone(); X[..., 2] = 0
        if not s.fl['pairs']: P = P * 0
        f['P'] = P; f['X'] = X; return f
    def ctx(s, f): return s.r2(s.t(s.r1(s.tok(f)), f['P']))
    def forward(s, f): f = s.mask(f); S, b, e, e0 = s.h1(s.ctx(f), f); return [(S, b, e, e0) if s.fl['ends'] else (S, b, e * 0, e0 * 0)]
    def loss(s, f, it=0): return C.nll(*s(f)[-1], f['y'])[0].mean() / f['y'].shape[1]
    def split(s, f, how='risk', n=500):
        q = s(f)[-1]; return C.decode_risk(*q, n=n) if how == 'risk' else C.decode_best(*q) if how == 'best' else C.decode_vote(*q, n=n) if how == 'vote' else C.greedy(q[0], q[1])


class ByLink(Duet):
    """same scores, same decision; the training never sees a complete split: event j selects its predecessor (or 'first event') on its own"""
    def loss(s, f, it=0):
        S, b, e, e0 = s(f)[-1]; B, N, _ = S.shape; y = f['y']; tgt = np.full((B, N), N)
        for k in range(B):
            last = {}
            for j in range(N):
                if y[k, j] in last: tgt[k, j] = last[y[k, j]]
                last[y[k, j]] = j
        mask = torch.ones(N, N, dtype=torch.bool).triu(1); q = torch.cat([S.masked_fill(~mask, -1e9), b[:, None]], 1)[:, :, 1:]      # column j: all earlier events, then 'first event'
        return F.cross_entropy(q, torch.from_numpy(tgt)[:, 1:])
    def split(s, f, how='risk', n=500): S, b, e, e0 = s(f)[-1]; return C.decode_risk(S, b, e * 0, e0 * 0, n=n)


# ------------------------------------------------------------------------------------------------ separation networks
class S4D(nn.Module):
    """diagonal state-space layer, both directions"""
    def __init__(s, D, M=16): super().__init__(); s.n = nn.LayerNorm(D); s.dt = nn.Parameter(torch.rand(2, D, 1) * 3 - 4.5); s.re = nn.Parameter(torch.log(torch.full((2, D, M), .5))); s.im = nn.Parameter(math.pi * torch.arange(M).float().expand(2, D, M).clone()); s.c = nn.Parameter(torch.randn(2, D, M, 2) * .5); s.g = nn.Linear(D, 2 * D); s.o = nn.Linear(D, D)
    def forward(s, x):
        N = x.shape[1]; u = s.n(x).transpose(1, 2); A = torch.complex(-s.re.exp(), s.im) * s.dt.exp(); K = 2 * torch.einsum('sdm,sdmn->sdn', torch.view_as_complex(s.c) * (torch.exp(A) - 1) / A, torch.exp(A[..., None] * torch.arange(N))).real; U = torch.fft.rfft(u, 2 * N)
        y = torch.fft.irfft(U * torch.fft.rfft(K[0], 2 * N), 2 * N)[..., :N] + torch.fft.irfft(U * torch.fft.rfft(K[1], 2 * N).conj(), 2 * N)[..., :N]; a, b = s.g(F.gelu(y.transpose(1, 2))).chunk(2, -1); return x + s.o(a * torch.sigmoid(b))


tl = lambda D: nn.TransformerEncoderLayer(D, 4, 2 * D, 0., batch_first=True, norm_first=True)


class Net(nn.Module):
    """sequence networks: kind = lstm, tcn, dprnn, sepf, gridnet, s4, tfm (pair-aware)"""
    def __init__(s, kind, out=1, D=D0):
        super().__init__(); s.pairs = kind == 'tfm'; s.kind = kind; s.e = Tokens(D); s.pe = nn.Parameter(torch.randn(256, D) * .02); s.o = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, out)); M = nn.ModuleList
        if kind == 'lstm': s.m = nn.LSTM(D, D // 2, 3, batch_first=True, bidirectional=True)
        if kind == 'tcn': s.m = M([nn.Sequential(nn.Conv1d(D, 2 * D, 1), nn.PReLU(), nn.GroupNorm(1, 2 * D), nn.Conv1d(2 * D, 2 * D, 3, padding=2 ** (i % 6), dilation=2 ** (i % 6), groups=2 * D), nn.PReLU(), nn.GroupNorm(1, 2 * D), nn.Conv1d(2 * D, D, 1)) for i in range(12)])
        if kind == 'dprnn': s.p = M([Rnn(D) for _ in range(4)]); s.q = M([Rnn(D) for _ in range(4)])
        if kind == 'sepf': s.p = M([tl(D) for _ in range(3)]); s.q = M([tl(D) for _ in range(3)])
        if kind == 'gridnet': s.p = M([Rnn(D) for _ in range(3)]); s.q = M([Rnn(D) for _ in range(3)]); s.t = M([tl(D) for _ in range(3)])
        if kind == 's4': s.m = M([S4D(D) for _ in range(5)])
        if kind == 'tfm': s.m = M([BiasAttn(D) for _ in range(4)])
    def body(s, f):
        h = s.e(f); B, N, D = h.shape; h = h + s.pe[:N]
        if s.kind == 'lstm': h = h + s.m(h)[0]
        elif s.kind == 'tcn':
            h = h.transpose(1, 2)
            for m in s.m: h = h + m(h)
            h = h.transpose(1, 2)
        elif s.kind in ('dprnn', 'sepf', 'gridnet'):
            k = 16; N0 = N; h = F.pad(h, (0, 0, 0, -N % k)); N = h.shape[1]; n = N // k; ch = lambda z, w: w(z.reshape(B * n, k, D)).reshape(B, n, k, D).transpose(1, 2).reshape(B * k, n, D); bk = lambda z: z.reshape(B, k, n, D).transpose(1, 2).reshape(B, N, D)
            for i in range(len(s.p)):
                h = bk(s.q[i](ch(h, s.p[i])))
                if s.kind == 'gridnet': h = s.t[i](h)
            h = h[:, :N0]
        elif s.kind == 's4':
            for m in s.m: h = m(h)
        elif s.kind == 'tfm':
            for m in s.m: h = m(h, f['P'])
        return h
    def forward(s, f): return s.o(s.body(f))


class PIT(Net):
    def loss(s, f, it=0): o = s(f)[..., 0]; y = torch.from_numpy(f['y']).float(); a = F.binary_cross_entropy_with_logits(o, y, reduction='none').mean(1); b = F.binary_cross_entropy_with_logits(o, 1 - y, reduction='none').mean(1); return torch.minimum(a, b).mean()
    def split(s, f): return (s(f)[..., 0] > 0).long().numpy()


def two_means(V):
    P = []
    for z in V:
        u = np.linalg.svd(z - z.mean(0), full_matrices=False)[0]; a = (u[:, 0] > 0) * 1
        for _ in range(15): c = [z[a == k].mean(0) if (a == k).any() else z[0] for k in (0, 1)]; n = (((z - c[0]) ** 2).sum(1) > ((z - c[1]) ** 2).sum(1)) * 1; a, ok = n, (n == a).all();
        P.append(a)
    return np.array(P)


class DPCL(Net):
    """deep clustering: embeddings of one resident point the same way"""
    def __init__(s, kind='lstm', D=D0): super().__init__(kind, 20, D)
    def loss(s, f, it=0): v = F.normalize(s(f), dim=-1); y = torch.from_numpy(f['y']).float(); y = torch.stack([y, 1 - y], -1); return ((v @ v.transpose(1, 2) - y @ y.transpose(1, 2)) ** 2).mean()
    def split(s, f): return two_means(F.normalize(s(f), dim=-1).numpy())


class EDA(Net):
    """encoder-decoder attractors: an LSTM reads the events and emits one attractor per resident"""
    def __init__(s, D=D0): super().__init__('tfm', D, D); s.enc = nn.LSTM(D, D, batch_first=True); s.dec = nn.LSTM(D, D, batch_first=True)
    def logits(s, f): h = s(f); p = torch.argsort(torch.rand(h.shape[1])) if s.training else torch.arange(h.shape[1]); _, st = s.enc(h[:, p]); A, _ = s.dec(h.new_zeros(len(h), 2, h.shape[2]), st); return (h @ A.transpose(1, 2)) / 8
    def loss(s, f, it=0): o = s.logits(f); y = torch.from_numpy(f['y']); a = F.cross_entropy(o.transpose(1, 2), y, reduction='none').mean(1); b = F.cross_entropy(o.transpose(1, 2), 1 - y, reduction='none').mean(1); return torch.minimum(a, b).mean()
    def split(s, f): return s.logits(f).argmax(-1).numpy()


class Edge(Net):
    """link classifier: every pair is judged on its own with a cross-entropy, and the two best chains are found by the recursion with maxima"""
    def __init__(s, D=D0): super().__init__('tfm', 1, D); s.h = LinkHead(D)
    def scores(s, f): return s.h(s.body(f), f)
    def loss(s, f, it=0):
        S, b, _, _ = s.scores(f); G = torch.from_numpy(np.stack([C.gold(y)[0] for y in f['y']])).float(); I, J = torch.triu_indices(S.shape[1], S.shape[1], 1); l = F.binary_cross_entropy_with_logits(S[:, I, J], G[:, I, J], pos_weight=torch.tensor(8.)); return l
    def split(s, f, flow=True): S, b, e, e0 = s.scores(f); z = torch.zeros_like(b); return C.decode_best(S, z, z, e0 * 0) if flow else C.greedy(S, z - 1.)


class BC(nn.Module):
    """behavior cloning of an assignment policy (arXiv 2611.06296): a causal transformer sees past events with their assigned resident and assigns the current one"""
    def __init__(s, D=D0): super().__init__(); s.e = Tokens(D); s.y = nn.Embedding(3, D); s.pe = nn.Parameter(torch.randn(256, D) * .02); s.m = nn.ModuleList([BiasAttn(D, np_=NP + 2) for _ in range(3)]); s.o = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1)); s.l = nn.Embedding(2, D)
    def run(s, f, y, n=None):
        """logit that event j belongs to resident B given the residents of the events before j. y[:, j] may hold anything for the newest event"""
        N = y.shape[1]; g = dict(X=f['X'][:, :N], a=f['a'][:, :N], R=f['R'][:, :N, :N]); h0 = s.e(g) + s.pe[:N]; past = h0 + s.l(y); cur = h0; mask = torch.ones(N, N, dtype=torch.bool).tril(-1); mask[0, 0] = True; Z = torch.cat([f['P'][:, :N, :N], torch.stack([(y[:, None] == 0).float().expand(-1, N, -1), (y[:, None] == 1).float().expand(-1, N, -1)], -1)], -1)
        for m in s.m:       # queries are the current events without a source, keys the past events with their sources
            B, _, D = cur.shape; q = m.q(m.n1(cur)).view(B, N, 3, m.H, D // m.H).permute(2, 0, 3, 1, 4)[0]; k, v = m.q(m.n1(past)).view(B, N, 3, m.H, D // m.H).permute(2, 0, 3, 1, 4)[1:]; b = m.b(Z).permute(0, 3, 1, 2).masked_fill(~mask, -1e9); u = m.o(F.scaled_dot_product_attention(q, k, v, attn_mask=b).transpose(1, 2).reshape(B, N, D)); cur = cur + u; cur = cur + m.f(m.n2(cur)); past = past + u; past = past + m.f(m.n2(past))
        return s.o(cur)[..., 0]
    def loss(s, f, it=0): y = torch.from_numpy(f['y'] != f['y'][:, :1]).long(); o = s.run(f, y); return F.binary_cross_entropy_with_logits(o[:, 1:], y[:, 1:].float())
    def split(s, f):
        N = f['X'].shape[1]; B = len(f['X']); y = torch.zeros(B, N, dtype=torch.long)
        for j in range(1, N): y[:, j] = (s.run(f, y[:, :j + 1])[:, j] > 0).long()
        return y.numpy()


def make(name):
    return {'Duet': Duet, 'LSTM-PIT': lambda: PIT('lstm'), 'Conv-TasNet': lambda: PIT('tcn'), 'DPRNN': lambda: PIT('dprnn'), 'SepFormer': lambda: PIT('sepf'), 'TF-GridNet': lambda: PIT('gridnet'), 'S4 separator': lambda: PIT('s4'), 'Graph Transformer': lambda: PIT('tfm'), 'Deep clustering': DPCL, 'Attractor network': EDA, 'Link classifier': Edge, 'Behavior cloning': BC}[name]()


NEURAL = ['LSTM-PIT', 'Conv-TasNet', 'DPRNN', 'SepFormer', 'TF-GridNet', 'S4 separator', 'Graph Transformer', 'Deep clustering', 'Attractor network', 'Link classifier', 'Behavior cloning']
