"""Constant for pairs of events that do not share a window, for the ten development sessions, and the number of parameters and the learning rate of every network. usage: farcheck.py"""
from lab import *
import run_all_duet_experiments as RA, published as PB
from day import day_scores
H, tr, T, TB, V, ad, sd = RA.setup('apt', 0); p = np.random.default_rng(1).permutation(26); S = [ad[i] for i in p[:10]]
for far in (0., -3., -6., -9., -12.):
    z = []
    for s in range(3):
        net = M.Duet(); net.load_state_dict(torch.load(CACHE + f'main/apt_0_{s}_Duet.pt')); net.eval()
        for a in S: q = day_scores(net, a, T, 'adlmr', n=min(L, len(a['t'])), step=32, far=far); y = M.C.min_risk(M.C.sample(*q, 300, 0), M.C.viterbi(*q)[1][None].astype(np.int8), 60)[0].astype(int); z.append(PB.local(y[a['map']], a['raw'], 16)[2])
    print('constant', far, 'development sessions ARI %.3f' % np.mean(z), flush=True)
print({n: sum(x.numel() for x in M.make(n).parameters()) for n in ['Duet'] + M.NEURAL}, RA.LR)
