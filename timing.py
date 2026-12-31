"""Time from one onset of a motion detector to its next one: detectors of the CASAS homes, detectors of household 1, and the CASAS days replayed through the timing of household 1. No source is used."""
from lab import *
import real as RL, replay
raw, _ = load_apartment(); sd, sds = RL.sdhar(raw); ev = [e for e in raw['sdhar']['ev'] if e[1] in RL.SDROOM]; pr = replay.detector_profile(ev, sorted({e[1] for e in ev})); md = lambda k: tuple(np.median([v for n, v in pr.items() if n[0] == k and v[1] > 0], 0)); H = load_homes(); hs = H.names[::6]; G = replay.refitted(H, hs, 1, seed=0, have=set(sds[:, 0].tolist()), pulse=md('m'), touch=md('v'))
def gaps(t, s, ok): return np.concatenate([np.diff(t[s == k]) for k in np.unique(s) if ok(k)] + [[]])
A = np.concatenate([gaps(t, s, lambda k: H.sens[h][k][2] != 2) for h in hs for t, s, u in H.rec[h][:15]])
t, s = np.array([e[0] for e in ev]), np.array([e[1] for e in ev]); B = np.concatenate([np.diff(np.sort(t[s == k])) for k in np.unique(s) if k[0] == 'm']); C = []; r = np.random.default_rng(0)
for h in G.rec:
    on, dead = G.det[h]
    for t, s, u in G.rec[h][:15]: t2 = t.copy(); k, _ = rerecord(t2, s, u, np.zeros(len(t), np.int8), HOLD, on, dead); C.append(gaps(t2[k], s[k], lambda q: 55 < dead[q] < 65))
C = np.concatenate(C); pickle.dump(dict(casas=A, couple=B, replay=C, motion=md('m'), touch=md('v')), open(CACHE + 'timing.pkl', 'wb')); print([(len(x), np.percentile(x, [2, 10, 25, 50, 75]).round(1)) for x in (A, B, C)])
