"""Real recordings split by Duet with the semi-Markov model of one resident inside the exact layer (weight 0.3).
usage: realmix.py pairs            26 sessions
       realmix.py h1 | h2          households 1 and 2
       realmix.py old home,home    days of households.py that were split before
       realmix.py new home,home    up to 20 further days per home, also split by all other methods"""
import sys, json, time
from lab import *
import classic as K, real as RL
from day import day_scores
W_ = .3; MAIN = CACHE + 'main/'; OUT = CACHE + 'extra/'; CFG = setting('classic_cfg.json'); C = M.C
def load(w, n='Duet'): net = M.make(n); net.load_state_dict(torch.load(w)); return net.eval()
def mixed(net, a, T, h, TB, step, w=W_):
    """scores of the whole recording: network plus weight times the log probability of the next room and gap"""
    S, b, e, e0 = day_scores(net, a, T, h, n=min(L, len(a['t'])), step=step, far=-6.)
    P = K.table_scores(feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([T.ix[h]])), T), TB, CFG['f_rh'], CFG['f_lag'])[0].astype(np.float64); return S + w * P, b + w * CFG['f_b0'], e, e0
def solve(q, n=300): return C.min_risk(C.sample(*q, n, 0), C.viterbi(*q)[1][None].astype(np.int8), 60)[0].astype(np.int8)
def tb(H, d, F_, f): return K.solo_table(H, d + [h for i, q in enumerate(F_) if i != f for h in q])


if __name__ == '__main__':
    part = sys.argv[1]; t0 = time.time()
    if part == 'pairs':
        import run_all_duet_experiments as RA
        H, tr, T, TB, V, ad, sd = RA.setup('apt', 0); O = {}
        for s in range(5):
            net = load(MAIN + f'apt_0_{s}_Duet.pt')
            for a in ad: O[s, a['name']] = solve(mixed(net, a, T, 'adlmr', TB, 32))
        H, d = load_homes(), None; d, F_ = split_homes(H.names); X = RA.setup('homes', 0); T = X[2]
        for f in range(5):
            net = load(MAIN + f'homes_{f}_0_Duet.pt'); B = tb(H, d, F_, f)
            for a in ad: O[f'homes {f}', a['name']] = solve(mixed(net, a, T, 'adlmr', B, 32))
        pickle.dump(O, open(OUT + 'mix_pairs.pkl', 'wb'))
    if part == 'h1':
        import run_all_duet_experiments as RA
        H, tr, T, TB, V, ad, sd = RA.setup('sdw', 0); O = {}
        for s in range(5):
            net = load(MAIN + f'sdw_0_{s}_Duet.pt')
            for a in sd: O[s, a['name']] = solve(mixed(net, a, T, 'sdhar', TB, 64))
            print(s, '%.0fs' % (time.time() - t0), flush=True)
        H = load_homes(); d, F_ = split_homes(H.names); T = RA.setup('homes', 0)[2]
        for f in range(5):
            net = load(MAIN + f'homes_{f}_0_Duet.pt'); B = tb(H, d, F_, f)
            for a in sd: O[f'homes {f}', a['name']] = solve(mixed(net, a, T, 'sdhar', B, 64))
        pickle.dump(O, open(OUT + 'mix_h1.pkl', 'wb'))
    if part == 'h2':
        import couples2 as C2
        H = load_homes(); d, F_ = split_homes(H.names); D, sens = C2.days_wide('tulum'); st = [(a['t'], a['s']) for a in D]; R = np.concatenate([f(st) for f in (rhythm_from, correlogram)], -1); T = Table(['tulum'], {'tulum': sens}, {'tulum': R}); old = pickle.load(open(CACHE + 'couples2_tulum_0.pkl', 'rb')); D0 = C2.days('tulum')[0]; D0 = [a for a in D0 if (a['y'] == 0).any() and (a['y'] == 1).any()]; fold = {a['name']: i % 5 for i, a in enumerate(D0)}; D = [a for a in D if a['name'] in fold or ((a['y'] == 0).any() and (a['y'] == 1).any())]; O = {}
        for i, a in enumerate(D): fold.setdefault(a['name'], i % 5)
        for f in range(5):
            net = load(MAIN + f'homes_{f}_0_Duet.pt'); B = tb(H, d, F_, f)
            for a in D:
                if fold[a['name']] == f: O[a['name']] = solve(mixed(net, a, T, 'tulum', B, 64))
        pickle.dump(O, open(OUT + 'mix_h2.pkl', 'wb'))
    if part in ('old', 'new'):
        import households as HH
        H = load_homes(); d, F_ = split_homes(H.names); BT = [tb(H, d, F_, f) for f in range(5)]
        for home in sys.argv[2].split(','):
            if os.path.exists(OUT + f'mix_{part}_{home}.pkl'): continue
            O = pickle.load(open(OUT + f'household_{home}.pkl', 'rb')); D, sens = HH.load(home, HH.GAP); st = [(a['t'], a['s']) for a in D]; R = np.concatenate([f(st) for f in (rhythm_from, correlogram)], -1); T = Table([home], {home: sens}, {home: R}); E = O['data'][0]; seen = {a['name'] for a in E}
            if part == 'new': E = HH.chosen([a for a in D if a['name'] not in seen]); O = {}
            if not E: print(home, 'has no further days with known sources', flush=True); continue
            O['data'] = (E, sens); t0 = time.time()
            for f in range(5):
                S = [a for i, a in enumerate(E) if i % 5 == f]; net = load(MAIN + f'homes_{f}_0_Duet.pt')
                for a in S:
                    O['Duet mixed', a['name']] = solve(mixed(net, a, T, home, BT[f], 64))
                    if part == 'new': O['Duet', a['name']] = solve(day_scores(net, a, T, home, n=min(L, len(a['t'])), step=64, far=-6.))
                if part == 'old': continue
                for a in S:
                    w = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([0])), T)
                    for n in HH.METHODS:
                        if n in K.CLASSIC: O[n, a['name']] = np.asarray(K.run(n, w, T, BT[f], CFG))[0].astype(np.int8)
                    del w
                for n in HH.METHODS:
                    if n in K.CLASSIC: continue
                    net = load(CACHE + 'main/homes_%d_0_%s.pt' % (f, n.replace(' ', '_')), n)
                    for a in S: O[n, a['name']] = RL.stitch(lambda W: predict(net.split, W, T, pairs=getattr(net, 'pairs', True)), a, T, home).astype(np.int8)
            pickle.dump(O, open(OUT + f'mix_{part}_{home}.pkl', 'wb')); print(part, home, len(E), 'days %.0fs' % (time.time() - t0), flush=True)
    print(part, 'finished %.0fs' % (time.time() - t0), flush=True)
