"""Weight of the semi-Markov model for virtual couples in the 13 design homes, with the network trained on the other 50 homes (design.py 'Duet||1500|2e-3|0'), and the constant for pairs of events that do not share a window. usage: mixcheck.py"""
from lab import *
import classic as K, day as DY, json
H = load_homes(); d, F_ = split_homes(H.names); tr = [h for f in F_ for h in f]; T = tables(H, H.names); CFG = setting('classic_cfg.json'); TB = K.solo_table(H, tr); net = M.Duet(); net.load_state_dict(torch.load(CACHE + 'design/Duet_base_1500_2e-3_0.pt')); net.eval(); C = M.C
W, hs = testset(H, d, 32, 11); V = pack(W, [T.ix[h] for h in hs]); pr = lambda f: K.table_scores(f, TB, CFG['f_rh'], CFG['f_lag'])
if __name__ == '__main__':
    R = {}
    for l in (0., .1, .2, .3, .4, .5, .75, 1., 1.5):
        def split(b): S, b_, e, e0 = net(b)[-1]; return C.decode_risk(S + l * torch.from_numpy(pr(b)), b_ + l * CFG['f_b0'], e, e0, n=500)
        z = score(predict(split, V, T), V['y'])[:, 0].reshape(13, 32).mean(1); R[l] = z; print('weight', l, 'design homes ARI %.4f' % z.mean(), 'against weight 0: better in %d of 13' % (z > R[0.]).sum(), flush=True)
    D = DY.days(H, d, 2, 71)
    for l in (0., .3):
        Q = []
        for x in D: q = DY.day_scores(net, x, T, x['home'], far=0.); P = pr(feats(dict(t=x['t'][None], s=x['s'][None], u=x['u'][None], y=x['y'][None], h=np.array([T.ix[x['home']]])), T))[0].astype(np.float64); Q.append((q, P))
        for far in (-6., -3., -1., 0., 1., 2.):
            z = []
            for x, ((S, b, e, e0), P) in zip(D, Q): N = len(b); S2 = S.copy(); i, j = np.triu_indices(N, 1); w = (j - i) >= L; miss = np.zeros_like(S2, bool); miss[i[w], j[w]] = True; S2[miss | (S2 == 0)] = far; b2 = np.where(b == 0, far, b); z.append(ari(DY.solve_day(S2 + l * P, b2 + l * CFG['f_b0'], e, e0, 100), x['y']))
            print('whole days, weight', l, 'constant', far, 'ARI %.4f' % np.mean(z), flush=True)
