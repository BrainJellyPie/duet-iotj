"""Further tests with the networks of the main comparison.
usage: further_tests.py part [args]
labels   a network trained only with labeled sessions of the test apartment, applied to the 50 homes and to household 1
solo f   days with a single resident: what the networks of group f make of them, before and after 300 further steps in which 15% of the windows hold one resident
decode   training with the exact layer or link by link, crossed with four ways to turn scores into a split
time     computing time of whole days on one core"""
import sys, json, time, glob
from lab import *
import classic as K, real as RL
part = sys.argv[1]; MAIN = CACHE + 'main/'; OUT = CACHE + 'extra/'; os.makedirs(OUT, exist_ok=True)
ALL = lambda f, n='Duet': CACHE + f'main/homes_{f}_0_{n}.pt'.replace(' ', '_')


def load(w, n='Duet'): net = M.make(n); net.load_state_dict(torch.load(w)); return net.eval()


def homes_set(n=32):
    H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); return H, d, F_, T


if part == 'labels':
    import run_all_duet_experiments as RA, labeled_sessions as LS
    H0, tr, T0, TB, V, ad, sd = RA.setup('apt', 0); p = np.random.default_rng(1).permutation(26); DEV = [ad[i] for i in p[:10]]; H, d, F_, T = homes_set(); O = {}
    raw, _ = load_apartment(); S, sds = RL.sdhar(raw); R = np.concatenate([f([(a['t'], a['s']) for a in S]) for f in (rhythm_from, correlogram)], -1); TS = Table(['sdhar'], {'sdhar': sds}, {'sdhar': R}); r0 = np.concatenate([f([(a['t'], a['s']) for a in S]) for f in (rhythm_from, correlogram)], -1)
    for s in (0, 1, 2):
        P = LS.couples(DEV, 200 * 16, np.random.default_rng([5, s, 10]), T0); torch.manual_seed(s); net = M.Duet(); fit(net, P, T0, 200, lr=2e-3, seed=s); torch.save(net.state_dict(), OUT + f'labels_only_{s}.pt'); z = []
        for f in range(5): W, hs = testset(H, F_[f], 32, 21); B = pack(W, [T.ix[h] for h in hs]); q = predict(net.split, B, T); O['homes', s, f] = q.astype(np.int8); z.append(score(q, B['y'])[:, 0].mean())
        for a in S: O['sdhar', s, a['name']] = RA.whole(net, a, TS, 'sdhar')
        print('labels only, training', s, 'ARI in the 50 homes %.4f' % np.mean(z), flush=True); pickle.dump(O, open(OUT + 'labels_only.pkl', 'wb'))

if part == 'solo':
    f = int(sys.argv[2])
    if os.path.exists(OUT + f'solo_{f}.npz'): sys.exit()
    H, d, F_, T = homes_set(); tr = d + [h for i, q in enumerate(F_) if i != f for h in q]
    def solo(homes, n, seed):
        r = np.random.default_rng([seed, f]); W, h = [], []
        while len(W) < n:
            x = homes[len(W) % len(homes)]; D = H.rec[x][r.integers(len(H.rec[x]))]; t, s, u = D[:3]
            if len(t) <= L: continue
            i = r.integers(0, len(t) - L); W.append((t[i:i + L], s[i:i + L], u[i:i + L].astype(float), np.zeros(L, np.int64), np.zeros(L, np.int16))); h.append(T.ix[x])
        return pack(W, h)
    V1 = solo(F_[f], 160, 31); W, hs = testset(H, F_[f], 32, 21); V2 = pack(W, [T.ix[h] for h in hs]); net = load(ALL(f)); O = dict(h1=V1['h'], h2=V2['h'], y2=V2['y'], t1=V1['t'], s1=V1['s'])
    O['before1'] = predict(net.split, V1, T); O['before2'] = predict(net.split, V2, T); P = pool(H, tr, 300 * 16, 900 + f, T); Q = solo(tr, 300 * 16, 32); k = np.random.default_rng(f).random(300 * 16) < .15; [P.__setitem__(a, np.where(k.reshape((-1,) + (1,) * (P[a].ndim - 1)), Q[a], P[a])) for a in P]; t0 = time.time(); fit(net, P, T, 300, lr=5e-4, seed=0); torch.save(net.state_dict(), OUT + f'solo_{f}.pt'); O['after1'] = predict(net.split, V1, T); O['after2'] = predict(net.split, V2, T); np.savez_compressed(OUT + f'solo_{f}.npz', **O)
    for k in ('before', 'after'): m = np.minimum(O[k + '1'].mean(1), 1 - O[k + '1'].mean(1)); print(f, k, 'solo windows: share given to a second person, mean %.3f, windows with none %.3f, below 5%% %.3f' % (m.mean(), (m == 0).mean(), (m < .05).mean()), '| couples ARI %.4f' % score(O[k + '2'], V2['y'])[:, 0].mean(), '%.0fs' % (time.time() - t0), flush=True)

if part == 'decode':
    H, d, F_, T = homes_set(); O = {}
    for f in range(5):
        W, hs = testset(H, F_[f], 32, 21); V = pack(W, [T.ix[h] for h in hs])
        for n, w in (('exact', ALL(f)), ('link', MAIN + f'abl_{f}_link_by_link.pt')):
            if not os.path.exists(w): continue
            net = load(w)
            for how in ('risk', 'best', 'vote', 'greedy'):
                def split(b): S, b_, e, e0 = net(b)[-1]; q = (S, b_, e, e0) if n == 'exact' else (S, b_, e * 0, e0 * 0); return M.C.decode_risk(*q, n=500) if how == 'risk' else M.C.decode_best(*q) if how == 'best' else M.C.decode_vote(*q, n=500) if how == 'vote' else M.C.greedy(q[0], q[1])
                O[n, how, f] = score(predict(split, V, T), V['y'])[:, 0].reshape(10, 32).mean(1)
        print(f, {k[:2]: round(float(v.mean()), 4) for k, v in O.items() if k[2] == f}, flush=True)
    pickle.dump(O, open(OUT + 'decode.pkl', 'wb'))

if part == 'time':
    import day as DY, resource
    H, d, F_, T = homes_set(); net = load(ALL(0)); D = DY.days(H, F_[0], 1, 81); r = []
    for x in D:
        N = len(x['t']); t0 = time.process_time(); q = DY.day_scores(net, x, T, x['home'], far=0.); t1 = time.process_time(); DY.solve_day(*q); r.append((N, t1 - t0, time.process_time() - t1))
    print(np.round(r, 2)); print('median events, network, layer and search (s)', np.median(r, 0).round(2), 'peak memory MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
