"""Training with one ordinary home, and three times as many training steps, in the first group of homes; link-by-link training in the households.
usage: long_training.py onehome k                 network trained with one CASAS home (k = 0, 1, 2)
       long_training.py linkcls                   link classifier, 4500 steps, with its own decision and with the least expected error
       long_training.py bylink                    network of Duet trained link by link, 4500 steps
       long_training.py duet                      Duet, 4500 steps, and the differences to the three networks above
       long_training.py realbylink home,home id   households 2 (tulum) to 12 split by the networks of ablate.py 'link by link'"""
import sys, json, time
from lab import *
import classic as K
part = sys.argv[1]; OUT = CACHE + 'extra/'; MAIN = CACHE + 'main/'; H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); tr = d + [h for i, q in enumerate(F_) if i for h in q]; W, hs = testset(H, F_[0], 32, 21); V = pack(W, [T.ix[h] for h in hs]); hm = lambda P: score(P, V['y'])[:, 0].reshape(10, 32).mean(1); t0 = time.time()
if part == 'onehome':
    k = int(sys.argv[2]); q = [h for h in np.random.default_rng(5).permutation(tr) if len(H.rec[h]) >= 40]; x = q[k]; P = pool(H, [x], 1500 * 16, 7, T); torch.manual_seed(0); net = M.Duet(); fit(net, P, T, 1500, lr=2e-3, seed=0); torch.save(net.state_dict(), OUT + f'onehome_{k}.pt'); z = hm(predict(net.split, V, T)); np.save(OUT + f'onehome_{k}.npy', z); print('one home', x, len(H.rec[x]), 'days', len(H.sens[x]), 'sensors ARI %.3f %.0fs' % (z.mean(), time.time() - t0), flush=True)
if part == 'linkcls':
    LR = setting('lr.json'); P = pool(H, tr, 4500 * 16, 7, T); torch.manual_seed(0); net = M.make('Link classifier'); fit(net, P, T, 4500, lr=LR.get('Link classifier', 2e-3), seed=0); torch.save(net.state_dict(), OUT + 'linkcls_4500.pt')
    def risk(b): S, b_, e, e0 = net.scores(b); z = torch.zeros_like(b_); return M.C.decode_risk(S, z, z, e0 * 0, n=500)
    a, b = hm(predict(net.split, V, T)), hm(predict(risk, V, T)); np.savez(OUT + 'linkcls_4500.npz', best=a, risk=b); print('link classifier 4500 steps: best path %.3f, least expected error %.3f %.0fs' % (a.mean(), b.mean(), time.time() - t0), flush=True)
if part == 'bylink':
    P = pool(H, tr, 4500 * 16, 7, T); torch.manual_seed(0); net = M.ByLink(); fit(net, P, T, 4500, lr=2e-3, seed=0); torch.save(net.state_dict(), OUT + 'bylink_4500.pt'); z = hm(predict(net.split, V, T)); np.save(OUT + 'bylink_4500.npy', z); print('link by link 4500 steps ARI %.3f %.0fs' % (z.mean(), time.time() - t0), flush=True)
if part == 'realbylink':
    import households as HH, realmix as RM, couples2 as C2; from day import day_scores; O = {}
    def run(home, E, T_, f):
        net = M.Duet(); net.load_state_dict(torch.load(MAIN + f'abl_{f}_link_by_link.pt')); net.eval(); TB = RM.tb(H, d, F_, f)
        for a in E:
            S, b, e, e0 = day_scores(net, a, T_, home, n=min(L, len(a['t'])), step=64, far=-6.); O['net', home, a['name']] = RM.solve((S, b, e * 0, 0.)); P = K.table_scores(feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([0])), T_), TB, RM.CFG['f_rh'], RM.CFG['f_lag'])[0].astype(np.float64); O['mix', home, a['name']] = RM.solve((S + .3 * P, b + .3 * RM.CFG['f_b0'], e * 0, 0.))
    for home in sys.argv[2].split(','):
        if home == 'tulum': D, sens = C2.days_wide('tulum'); old = pickle.load(open(CACHE + 'couples2_tulum_0.pkl', 'rb')); st = [(a['t'], a['s']) for a in D]; D0 = [a for a in C2.days('tulum')[0] if (a['y'] == 0).any() and (a['y'] == 1).any()]; fold = {a['name']: i % 5 for i, a in enumerate(D0)}; E = [a for a in D if ('Duet', a['name']) in old and a['name'] in fold]
        else: f0 = OUT + f'mix_new_{home}.pkl'; E, sens = pickle.load(open(f0 if os.path.exists(f0) else OUT + f'household_{home}.pkl', 'rb'))['data']; st = [(a['t'], a['s']) for a in HH.load(home, HH.GAP)[0]]; fold = {a['name']: i % 5 for i, a in enumerate(E)}
        R = np.concatenate([f([x for x in st]) for f in (rhythm_from, correlogram)], -1); T_ = Table([home], {home: sens}, {home: R}); [run(home, [a for a in E if fold[a['name']] == f], T_, f) for f in range(5)]; print(home, len(E), '%.0fs' % (time.time() - t0), flush=True); pickle.dump(O, open(OUT + f'realbylink_{sys.argv[3]}.pkl', 'wb'))
if part == 'duet':
    P = pool(H, tr, 4500 * 16, 7, T); torch.manual_seed(0); net = M.make('Duet'); fit(net, P, T, 4500, lr=2e-3, seed=0); torch.save(net.state_dict(), OUT + 'duet_4500.pt'); z = hm(predict(net.split, V, T)); np.save(OUT + 'duet_4500.npy', z); r = np.random.default_rng(0); from scipy.stats import wilcoxon
    q = np.load(OUT + 'linkcls_4500.npz'); O_ = {'link classifier, own decision': q['best'], 'link classifier, least expected error': q['risk'], 'Duet 1500 steps': hm(np.load(MAIN + 'homes_0_0_Duet.npz')['test'])}
    if os.path.exists(OUT + 'bylink_4500.npy'): O_['link by link 4500'] = np.load(OUT + 'bylink_4500.npy')
    print('Duet 4500 steps ARI %.3f %.0fs' % (z.mean(), time.time() - t0)); [print('  minus', n, '%.3f' % x.mean(), 'difference %.3f [%.3f, %.3f] better in %d of 10 p %.3f' % ((z - x).mean(), *np.percentile((z - x)[r.integers(0, 10, (10000, 10))].mean(1), [2.5, 97.5]), (z > x).sum(), wilcoxon(z, x).pvalue)) for n, x in O_.items()]
