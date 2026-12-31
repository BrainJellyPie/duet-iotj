"""Main comparison.
usage: run_all_duet_experiments.py regime fold seed steps 'method1;method2;...'
regime homes: train on virtual couples of the 53 homes outside the fold, test on the ten homes of the fold; the same networks are then applied, unchanged, to household 1 (sdhar) and to the 26 sessions of real pairs (adlmr)
regime sdw:   train on virtual couples of all 63 homes replayed through the detectors of household 1; test on household 1
regime apt:   train on virtual couples of visits of single participants to the test apartment, test on virtual couples of other participants and on the 26 sessions of real pairs. No source of a real pair is used.
Predictions and weights go to cache/main/<regime>_<fold>_<seed>_<method>.npz and .pt; all scores are computed later from these files."""
import sys, os, json, time
from lab import *
import classic as K, real as RL
OUT = CACHE + 'main/'; os.makedirs(OUT, exist_ok=True); CFG = setting('classic_cfg.json'); LR = setting('lr.json')


TOGETHER = dict(shift=300., both=.9)      # the two visits of a virtual couple start within 5 min of each other, and 90% of a window lies in the time in which both are in progress; {} lifts this rule


def setup(regime, fold):
    raw, solo = load_apartment(); ad = RL.adlmr(raw); sd, sds = RL.sdhar(raw)
    if regime == 'homes':
        H = load_homes(); d, F_ = split_homes(H.names); te = F_[fold]; tr = d + [h for i, f in enumerate(F_) if i != fold for h in f]; TB = K.solo_table(H, tr); R = {h: H.rhythm(h, np.random.default_rng([5, sum(map(ord, h))])) for h in H.names}
        R['adlmr'] = np.concatenate([f([(a['t'], a['s']) for a in ad]) for f in (rhythm_from, correlogram)], -1); R['sdhar'] = np.concatenate([f([(a['t'], a['s']) for a in sd]) for f in (rhythm_from, correlogram)], -1); T = Table(H.names + ['adlmr', 'sdhar'], {**H.sens, 'adlmr': raw['sens'], 'sdhar': sds}, R); W, hs = testset(H, te, 32, 21); return H, tr, T, TB, pack(W, [T.ix[h] for h in hs]), ad, sd
    if regime == 'sdw':
        import replay; H0 = load_homes(); ev = [e for e in raw['sdhar']['ev'] if e[1] in RL.SDROOM]; pr = replay.detector_profile(ev, sorted({e[1] for e in ev})); md = lambda k: tuple(np.median([v for n, v in pr.items() if n[0] == k and v[1] > 0], 0)); print('detector timing read from the log: motion %s, vibration %s' % (md('m'), md('v'))); H = replay.refitted(H0, H0.names, 5, seed=fold, have=set(sds[:, 0].tolist()), pulse=md('m'), touch=md('v')); TB = K.solo_table(H, H.names, 6); H.sens['sdhar'] = sds; R = dict(H.R); R['sdhar'] = np.concatenate([f([(a['t'], a['s']) for a in sd]) for f in (rhythm_from, correlogram)], -1); names = sorted(H.R); T = Table(names + ['sdhar'], {**{h: H.sens[h] for h in names}, 'sdhar': sds}, R); W, hs = testset(H, names[::9], 8, 21); return H, names, T, TB, pack(W, [T.ix[h] for h in hs]), [], sd
    who = sorted({k.split('/')[0] for k in solo}); p = np.random.default_rng(99).permutation(len(who)); part = lambda a, b: sorted(k for k in solo if k.split('/')[0] in {who[i] for i in p[a:b]}); te, va, tr = part(0, 60), part(60, 90), part(90, None)      # the participant is the unit of the division
    H = Homes({'train': [solo[n] for n in tr], 'valid': [solo[n] for n in va], 'test': [solo[n] for n in te]}, {k: raw['sens'] for k in ('train', 'valid', 'test')}); TB = K.solo_table(H, ['train'], 400); H.rhythm('train', np.random.default_rng(3), 60, shift=300.); R = {k: H.R['train'] for k in ('train', 'valid', 'test')}; R['adlmr'] = H.R['train']; T = Table(['train', 'valid', 'test', 'adlmr'], {k: raw['sens'] for k in ('train', 'valid', 'test', 'adlmr')}, R); W, hs = testset(H, ['test'], 320, 21, **TOGETHER); return H, ['train'], T, TB, pack(W, [T.ix['test']] * len(W)), ad, sd


def whole(net, a, T, k):
    """Duet reads links in overlapping windows but solves the whole recording with one exact layer"""
    from day import day_scores; q = day_scores(net, a, T, k, n=min(L, len(a['t'])), step=32 if k == 'adlmr' else 64, far=-6.); return M.C.min_risk(M.C.sample(*q, 300, 0), M.C.viterbi(*q)[1][None].astype(np.int8), 60)[0].astype(np.int8)


if __name__ == '__main__':
    regime, fold, seed, steps, names = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(';')
    H, tr, T, TB, V, ad, sd = setup(regime, fold); P = None; print('ready', len(V['h']), 'test windows', flush=True)
    for n in names:
        f_ = OUT + f'{regime}_{fold}_{seed}_{n}.npz'.replace(' ', '_')
        if os.path.exists(f_): continue
        t0 = time.time(); O = {}
        if n in K.CLASSIC: fn = lambda f: K.run(n, f, T, TB, CFG); pr = True
        else:
            if P is None and regime == 'sdw': import replay; W_, h_ = replay.candidates(H, tr, steps * 16, np.random.default_rng(100 * seed + 7)); P = pack(W_, [T.ix[h] for h in h_])
            if P is None: P = pool(H, tr, steps * 16, 100 * seed + 7 + fold, T, **(TOGETHER if regime == 'apt' else {}))
            if P is not None and not globals().get('_said'): _said = True; print('pool %.0fs' % (time.time() - t0), flush=True)
            torch.manual_seed(seed); net = M.make(n); w_ = f_[:-4] + '.pt'; net.load_state_dict(torch.load(w_)) if os.path.exists(w_) else fit(net, P, T, steps, lr=LR.get(n, 2e-3), seed=seed, log=1000, tag=n); net.eval(); torch.save(net.state_dict(), w_); fn = net.split; pr = getattr(net, 'pairs', True)
        O['train_s'] = time.time() - t0; O['test'] = predict(fn, V, T, pairs=pr).astype(np.int8); O['y'] = V['y']; O['h'] = V['h']
        for k, S in ((('adlmr', ad),) if ad else ()) + ((('sdhar', sd),) if regime in ('homes', 'sdw') else ()):
            for a in S:
                if n == 'Duet': O[f'{k}_{a["name"]}_whole'] = whole(net, a, T, k)
                O[f'{k}_{a["name"]}'] = RL.stitch(lambda W: predict(fn, W, T, pairs=pr), a, T, k, step=32 if k == 'adlmr' else 64).astype(np.int8)
        np.savez_compressed(f_, **O); z = score(O['test'], V['y']).mean(0); a_ = np.nan if not ad else np.mean([ari(O[f'adlmr_{a["name"]}'], a['y']) for a in ad]); s_ = np.nanmean([ari(O[f'sdhar_{a["name"]}'], a['y']) for a in sd if (a['y'] >= 0).sum() >= 20]) if regime in ('homes', 'sdw') else np.nan
        print('%-22s ARI %.4f acc %.4f bal %.4f link %.4f | ADLMR %.4f SDHAR %.4f | %.0fs' % (n, *z, a_, s_, time.time() - t0), flush=True)
