"""Evaluation sets made of real two-person recordings."""
import pickle, numpy as np
from data import *
from lab import ari, acc, bal, linkf1

ROOMS = ['bath', 'kitchen', 'bed', 'office', 'hall', 'living', 'away']
# household 1: the publication does not list the room of each sensor. The rooms were derived from the wristbands without using which resident was in a room (Section S-II-C).
SDROOM = dict(m1='bath', m2='office', m3='bed', m4='living', m5='living', m6='kitchen', m7='hall', m8='hall', c1='kitchen', c2='bath', c3='bed', c4='bed', c5='kitchen', c6='kitchen', c7='kitchen', c8='hall', v2='kitchen', v3='kitchen', v4='kitchen', v5='office', v6='living', v7='living', v8='living', v9='bed', v10='bed')


def adlmr(raw, hold=HOLD):
    """each session: merged events, the map from every raw event to its merged event, and the raw truth (0, 1, 2 = both)"""
    O = []
    for a in raw['adlmr']:
        t = a['t'] - a['t'][0]; s = a['s'].astype(np.int64); u = a['u'].astype(float); last = {}; T_, S_, E_, M_ = [], [], [], np.zeros(len(t), int)
        for i in range(len(t)):
            k = last.get(s[i], -1)
            if k >= 0 and t[i] <= E_[k] + hold: E_[k] = max(E_[k], t[i] + u[i]); M_[i] = k; continue
            last[s[i]] = len(T_); M_[i] = len(T_); T_.append(t[i]); S_.append(s[i]); E_.append(t[i] + u[i])
        y = np.full(len(T_), -1)
        for k in range(len(T_)):
            v = a['y'][M_ == k]; v = v[v < 2]; y[k] = -1 if len(v) == 0 or v.min() != v.max() else v[0]
        O.append(dict(name=a['name'], t=np.array(T_), s=np.array(S_), u=np.array(E_) - np.array(T_), y=y, map=M_, raw=a['y'], task=a['task'], t_raw=t, s_raw=s))
    return O


def windows(x, n=L, step=64, need=24, lo=.15):
    """windows of one long log with known sources"""
    W = []; N = len(x['t'])
    if N < n: return W
    for i in sorted(set(range(0, N - n + 1, step)) | {N - n}):
        y = x['y'][i:i + n]; k = y >= 0
        if k.sum() >= need and lo < y[k].mean() < 1 - lo: W.append((x['t'][i:i + n], x['s'][i:i + n], x['u'][i:i + n], y, np.zeros(n, np.int16)))
    return W


def beacon_grid(P):
    G = np.arange(0, 62 * 86400, 5.); t = P.t.values; r = P.room.map({k: i for i, k in enumerate(ROOMS)}).values; k = np.clip((t / 5).round().astype(int), 0, len(G) - 1); X = np.zeros((len(G) + 1, 7)); np.add.at(X, (k + 1, r), 1); K = np.cumsum(X, 0); O = np.full(len(G), -1)
    for w in (6, 3):
        a = np.clip(np.arange(len(G)) - w, 0, len(G)); b = np.clip(np.arange(len(G)) + w + 1, 0, len(G)); W = K[b] - K[a]; q = W.sum(1) > 0; top = W.argmax(1); O[q & (W.max(1) >= .7 * W.sum(1))] = top[q & (W.max(1) >= .7 * W.sum(1))]
    # a wristband counts as worn if it changed rooms within 20 min before or after
    ch = np.zeros(len(G) + 1); z = O[O >= 0]; i = np.where(O >= 0)[0]; c = i[1:][z[1:] != z[:-1]]; ch[c + 1] = 1; ch = np.cumsum(ch); a = np.clip(np.arange(len(G)) - 240, 0, len(G)); b = np.clip(np.arange(len(G)) + 241, 0, len(G)); return O, (ch[b] - ch[a]) >= 1


def sdhar(raw):
    """one log per day (4:00 to 4:00 local time). Known source: exactly one resident is in the room of the sensor, the other one is in another known room, and the first one wears the wristband"""
    ev = [e for e in raw['sdhar']['ev'] if e[1] in SDROOM]; names = sorted(SDROOM, key=lambda x: (x[0], int(x[1:]))); ix = {n: i for i, n in enumerate(names)}
    sens = np.array([(TYPES.index(SDROOM[n]), 0, dict(m=0, c=2, v=0)[n[0]]) for n in names], np.int16); t = np.array([e[0] for e in ev]); s = np.array([ix[e[1]] for e in ev]); u = np.array([e[2] for e in ev]); o = np.argsort(t, kind='stable'); t, s, u = t[o], s[o], u[o]
    g = [beacon_grid(raw['sdhar']['P'][k]) for k in (1, 2)]; T_, S_, U_, _, _ = overlay(t, s, u, *EMPTY, HOLD); k = np.clip((T_ / 5).round().astype(int), 0, len(g[0][0]) - 1); r = np.array([ROOMS.index(SDROOM[names[i]]) for i in S_]); a, b = g[0][0][k], g[1][0][k]; wa, wb = g[0][1][k], g[1][1][k]
    y = np.full(len(T_), -1); y[(a == r) & (b != r) & (b >= 0) & wa] = 0; y[(b == r) & (a != r) & (a >= 0) & wb] = 1; T_ = T_ + 2 * 3600 - 4 * 3600; d = np.floor(T_ / 86400).astype(int); O = []       # stored clock is UTC, the home is in Spain
    for q in np.unique(d):
        m = d == q
        if m.sum() >= 150: O.append(dict(name=f'day{q}', t=T_[m] - q * 86400., s=S_[m].astype(np.int64), u=U_[m], y=y[m]))
    return O, sens


def stitch(net_split, x, T, h, n=L, step=64):
    """split a long log with a method that reads n events: overlapping windows whose residents are matched in the overlap"""
    N = len(x['t']); st = sorted(set(range(0, max(N - n, 0) + 1, step)) | {max(N - n, 0)}); W = pack([(x['t'][i:i + n], x['s'][i:i + n], x['u'][i:i + n], np.zeros(min(n, N), int), np.zeros(min(n, N), np.int16)) for i in st], [T.ix[h]] * len(st)); P = net_split(W); V = np.zeros(N)
    for i, p in zip(st, P):
        q = p * 2. - 1; ov = V[i:i + n]; q = -q if (ov * q).sum() < 0 else q; V[i:i + n] = ov + q
    return (V > 0).astype(np.int64)
