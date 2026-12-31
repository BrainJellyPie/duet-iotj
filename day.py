"""Whole days of virtual couples. The link scores are averaged over overlapping windows, and one exact layer runs over the day (about 2,000 events), so residents do not have to be matched between windows.
usage: day.py fold                three days per home of the group, split by seven methods
       day.py 0 weights.pt        choice of the constant for pairs of events that do not share a window, in the design homes"""
import sys, json, time
from lab import *
import classic as K, real as RL
STEP = 64


def day_scores(net, x, T, h, n=L, step=STEP, far=-6.):
    """average link scores over all windows that contain both events; a link longer than a window gets the constant score `far`"""
    N = len(x['t']); st = sorted(set(range(0, N - n + 1, step)) | {N - n}); W = pack([(x['t'][i:i + n], x['s'][i:i + n], x['u'][i:i + n], np.zeros(n, int), np.zeros(n, np.int16)) for i in st], [T.ix[h]] * len(st)); S = np.zeros((N, N), np.float32); C_ = np.zeros((N, N), np.int16); b = np.full(N, far); e = np.zeros(N); up = np.triu(np.ones((n, n), bool), 1)
    with torch.no_grad():
        for a in range(0, len(st), 32):
            q = net(feats(W, T, np.arange(a, min(a + 32, len(st)))))[-1]
            for k, i in enumerate(st[a:a + 32]):
                S[i:i + n, i:i + n] += q[0][k].numpy() * up; C_[i:i + n, i:i + n] += up
                if i == 0: b[:n] = q[1][k].numpy()
                if i == N - n: e[N - n:] = q[2][k].numpy(); e0 = float(q[3][k])
    S = np.where(C_ > 0, S / np.maximum(C_, 1), far).astype(np.float64); return S, b.astype(float), e, e0


def solve_day(S, b, e, e0, n=200, seed=0): return M.C.min_risk(M.C.sample(S, b, e, e0, n, seed), M.C.viterbi(S, b, e, e0)[1][None].astype(np.int8), 60)[0]


def days(H, homes, n, seed):
    O = []
    for i, h in enumerate(homes):
        r = np.random.default_rng([seed, sum(map(ord, h))]); g = 0
        while g < n:
            t, s, u, y, o = H.couple(h, r, 5400.)
            if len(t) >= 256 and .15 < y.mean() < .85: O.append(dict(home=h, t=t, s=s, u=u, y=y.astype(np.int64))); g += 1
    return O


if __name__ == '__main__':
    OUT = CACHE + 'day/'; os.makedirs(OUT, exist_ok=True); fold = int(sys.argv[1]); CFG = setting('classic_cfg.json'); H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names)
    if len(sys.argv) > 2:      # choose the constant for long links on the design homes
        net = M.Duet(); net.load_state_dict(torch.load(sys.argv[2])); net.eval(); D = days(H, d, 2, 71); Q = [day_scores(net, x, T, x['home'], far=0.) for x in D]
        for far in (-3., -1., 0., 1., 2., 3.):
            z = []
            for x, (S, b, e, e0) in zip(D, Q): N = len(b); S2 = S.copy(); i, j = np.triu_indices(N, 1); far_ = (j - i) >= L; S2[i[far_], j[far_]] = far; miss = S2 == 0; b2 = np.where(b == 0, far, b); z.append(ari(solve_day(S2, b2, e, e0, 100), x['y']))
            print('far %.0f  ARI over whole days %.4f' % (far, np.mean(z)), flush=True)
        z = [ari(RL.stitch(lambda W: predict(net.split, W, T), x, T, x['home']), x['y']) for x in D]; print('window by window, names matched on the overlap %.4f' % np.mean(z)); sys.exit()
    FAR = setting('far.json')['far']; tr = d + [h for i, f in enumerate(F_) if i != fold for h in f]; TB = K.solo_table(H, tr); D = days(H, F_[fold], 3, 81); O = []; nets = {}
    for n in ('Duet', 'Deep clustering', 'DPRNN', 'Link classifier'): net = M.make(n); net.load_state_dict(torch.load(CACHE + 'main/homes_%d_0_%s.pt' % (fold, n.replace(' ', '_')))); nets[n] = net.eval()
    t0 = time.time()
    for x in D:
        room = H.sens[x['home']][:, 0][x['s']].astype(int); P = {}; q = day_scores(nets['Duet'], x, T, x['home'], far=FAR); P['Duet'] = solve_day(*q)
        for n in ('Deep clustering', 'DPRNN', 'Link classifier'): P[n] = RL.stitch(lambda W: predict(nets[n].split, W, T, pairs=getattr(nets[n], 'pairs', True)), x, T, x['home'])
        f = feats(dict(t=x['t'][None], s=x['s'][None], u=x['u'][None], y=x['y'][None], h=np.array([T.ix[x['home']]])), T, pairs=False); N = len(x['t'])
        for n in ('Factorial semi-Markov', 'Hypothesis tracking', 'sMRT tracker'): P[n] = RL.stitch(lambda W: predict(lambda f: K.run(n, f, T, TB, CFG), W, T), x, T, x['home'])
        O.append(dict(home=x['home'], t=x['t'].astype(np.float32), room=room.astype(np.int8), s=x['s'].astype(np.int16), y=x['y'].astype(np.int8), P={k: v.astype(np.int8) for k, v in P.items()}, ari={k: ari(v, x['y']) for k, v in P.items()}))
    pickle.dump(O, open(OUT + f'day_{fold}.pkl', 'wb')); print('%.0fs' % (time.time() - t0), {k: round(float(np.mean([o['ari'][k] for o in O])), 4) for k in O[0]['ari']})
