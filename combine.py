"""Weight of the semi-Markov model inside the exact layer: link score = network + weight * log probability of the next room and gap.
usage: combine.py pairs            ten development sessions
       combine.py h1               development days of household 1
       combine.py homes            virtual couples in the 50 homes
       combine.py ten home,home    every third (mn50: every second) of the days of households 3 to 12 that households.py splits"""
import sys, json, time
from lab import *
import classic as K, real as RL
from day import day_scores
part = sys.argv[1]; MAIN = CACHE + 'main/'; OUT = CACHE + 'extra/'; CFG = setting('classic_cfg.json'); LAM = [0., .1, .2, .3, .5, .75, 1., 1.5] if part in ('homes', 'pairs') else [0., .3, .5, 1.]; C = M.C
def load(w): net = M.Duet(); net.load_state_dict(torch.load(w)); return net.eval()
def prior(f, TB): return K.table_scores(f, TB, CFG['f_rh'], CFG['f_lag'])
def solve(S, b, e, e0, n=300): return C.min_risk(C.sample(S, b, e, e0, n, 0), C.viterbi(S, b, e, e0)[1][None].astype(np.int8), 60)[0].astype(np.int8)
def whole(net, a, T, h, TB, step, lam=LAM):
    q = day_scores(net, a, T, h, n=min(L, len(a['t'])), step=step, far=-6.); P = prior(feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([T.ix[h]])), T), TB)[0].astype(np.float64)
    return {l: solve(q[0] + l * P, q[1] + l * CFG['f_b0'], q[2], q[3]) for l in lam}


if part == 'homes':
    H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); O = {}
    for f in range(5):
        W, hs = testset(H, F_[f], 32, 21); V = pack(W, [T.ix[h] for h in hs]); net = load(MAIN + f'homes_{f}_0_Duet.pt'); TB = K.solo_table(H, d + [h for i, q in enumerate(F_) if i != f for h in q])
        for l in LAM:
            def split(b): S, b_, e, e0 = net(b)[-1]; return C.decode_risk(S + l * torch.from_numpy(prior(b, TB)), b_ + l * CFG['f_b0'], e, e0, n=300)
            O[l, f] = score(predict(split, V, T), V['y'])[:, 0].reshape(10, 32).mean(1)
        print(f, {l: round(float(O[l, f].mean()), 4) for l in LAM}, flush=True)
    print('50 homes', {l: round(float(np.mean([O[l, f] for f in range(5)])), 4) for l in LAM}); pickle.dump(O, open(OUT + 'combine_homes.pkl', 'wb'))

if part == 'pairs':
    import run_all_duet_experiments as RA, published as PB
    H, tr, T, TB, V, ad, sd = RA.setup('apt', 0); p = np.random.default_rng(1).permutation(26); O = {l: [] for l in LAM}
    for i in p[:10]:
        a = ad[i]
        for s in range(3):
            for l, y in whole(load(MAIN + f'apt_0_{s}_Duet.pt'), a, T, 'adlmr', TB, 32).items(): O[l].append(PB.local(y[a['map']].astype(int), a['raw'], 16)[2])
    print('ten development sessions', {l: round(float(np.mean(v)), 4) for l, v in O.items()})

if part in ('h1', 'ten'):
    from pair_agreement import table, agr
    H = load_homes(); d, F_ = split_homes(H.names); tb = lambda f: K.solo_table(H, d + [h for i, q in enumerate(F_) if i != f for h in q])
    if part == 'h1':
        import run_all_duet_experiments as RA
        X = RA.setup('sdw', 0); T, TB, sd = X[2], X[3], X[6]; raw, _ = load_apartment(); Q, sds = RL.sdhar(raw); E = [a for i, a in enumerate(Q) if i % 3 == 0]; P = {l: {} for l in LAM}; net = load(MAIN + 'sdw_0_0_Duet.pt')
        for a in E: [P[l].__setitem__(a['name'], y.astype(int)) for l, y in whole(net, a, T, 'sdhar', TB, 64).items()]
        X = table(E, P, sds[:, 0]); print('household 1, development days, different rooms', {l: agr(v)[0].round(3).tolist() for l, v in X.items()})
    else:
        import households as HH; Z = {h: pickle.load(open(OUT + f'household_{h}.pkl', 'rb'))['data'] for h in sys.argv[2].split(',')}
        for h, (D, sens) in Z.items():
            D = [a for a in D if (a['y'] == 0).any() and (a['y'] == 1).any()]; st = [(a['t'], a['s']) for a in HH.load(h, HH.GAP)[0]]; R = np.concatenate([f([x for x in st]) for f in (rhythm_from, correlogram)], -1); T = Table([h], {h: sens}, {h: R}); D = D[::2 if h == 'mn50' else 3]; P = {l: {} for l in LAM}
            for f in range(5):
                S = [a for i, a in enumerate(D) if i % 5 == f]; TB = tb(f); net = load(MAIN + f'homes_{f}_0_Duet.pt')
                for a in S: [P[l].__setitem__(a['name'], y.astype(int)) for l, y in whole(net, a, T, h, TB, 64).items()]
            X = table(D, P, sens[:, 0].astype(int) * 10 + sens[:, 1], True); print(h, len(D), 'days, different rooms', {l: agr(v)[0].round(3).tolist() for l, v in X.items()}, flush=True); pickle.dump((X, P), open(OUT + f'combine_{h}.pkl', 'wb'))
