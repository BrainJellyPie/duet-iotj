"""Trackers applied to whole real recordings (one solution per session or day). Writes cache/main/<regime>_whole_classic.pkl. usage: final_real.py"""
import run_all_duet_experiments as RA, sys, time
from lab import *
import classic as K
for regime in ('apt', 'sdw'):
    H, tr, T, TB, V, ad, sd = RA.setup(regime, 0); S, key = (ad, 'adlmr') if regime == 'apt' else (sd, 'sdhar'); O = {}; t0 = time.time()
    for n in ('Nearest sensor', 'sMRT tracker', 'Markov, greedy', 'Hypothesis tracking', 'Factorial semi-Markov'):
        for a in S: f = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([T.ix[key]])), T); O[n, a['name']] = np.asarray(K.run(n, f, T, TB, RA.CFG))[0].astype(np.int8)
        print(regime, n, '%.0fs' % (time.time() - t0), flush=True)
    pickle.dump(O, open(CACHE + f'main/{regime}_whole_classic.pkl', 'wb'))
