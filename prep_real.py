"""Recordings of two people with sources that are known independently of the methods -> cache/real_raw.pkl
adlmr   26 pairs in the test apartment; every event carries the numbers of the residents given by the annotators.
sdhar   household 1, 62 days; a wristband seen by one beacon per room gives the room of each resident every few seconds.
solo    participants who visited the test apartment alone (three CASAS releases with four studies). They supply the virtual couples for the apartment.
usage: prep_real.py"""
import glob, os, pickle, collections
import numpy as np, pandas as pd
from data import DATA, CACHE
D, OUT = DATA.rstrip('/'), CACHE + 'real_raw.pkl'; os.makedirs(CACHE, exist_ok=True)
TYPES = ['bath', 'bed', 'kitchen', 'living', 'office', 'dining', 'hall', 'entry', 'laundry', 'other']; TI = {k: i for i, k in enumerate(TYPES)}
# floor plan of the apartment (Chinook.jpg): room of every downstairs sensor
ROOM = {**{f'M{i}': 'living' for i in (1, 2, 3, 4, 5, 6, 7, 8)}, **{f'M{i}': 'dining' for i in (9, 10, 11, 12, 13, 14)}, **{f'M{i}': 'kitchen' for i in (15, 16, 17, 18, 51)}, **{f'M{i}': 'hall' for i in (19, 20, 21, 22, 23, 26)}, 'M24': 'entry', 'M25': 'entry',
        'D7': 'kitchen', 'D8': 'kitchen', 'D9': 'kitchen', 'D10': 'kitchen', 'D11': 'kitchen', 'D12': 'hall', 'D13': 'living', 'D14': 'kitchen', 'D15': 'kitchen', 'D16': 'kitchen'}
NAMES = sorted(ROOM, key=lambda s: (s[0] != 'M', int(s[1:]))); IX = {n: i for i, n in enumerate(NAMES)}
SENS = np.array([(TI[ROOM[n]], 0, 2 if n[0] == 'D' else 0) for n in NAMES], np.int16)


def norm(s): return s[0] + str(int(s[1:])) if s[1:].isdigit() else s


def hms(t):
    h, m, s = t.split(':'); return int(h) * 3600 + int(m) * 60 + float(s)


def pair_on_off(rows):
    """rows of (time, sensor, message, extra) -> onset, sensor, duration, extra of the ON row"""
    ev = []; on = {}
    for t, s, m, x in rows:
        if s not in IX: continue
        if m in ('ON', 'OPEN'):
            if s not in on: on[s] = len(ev); ev.append([t, IX[s], -1., x])
        elif m in ('OFF', 'CLOSE') and s in on: i = on.pop(s); ev[i][2] = t - ev[i][0]
    ev.sort(key=lambda e: e[0]); t = np.array([e[0] for e in ev]); u = np.array([e[2] for e in ev]); u = np.where(u < 0, 60., np.clip(u, 0, 7200))
    return t, np.array([e[1] for e in ev], np.int16), u.astype(np.float32), [e[3] for e in ev]


# ------------------------------------------------------------ ADLMR
A = []
for f in sorted(glob.glob(D + '/adlmr/adl_multipleresident/*.csv')):
    R = []
    for l in open(f):
        p = [x.strip() for x in l.strip().split(',')]
        if len(p) < 6 or p[4] not in ('1', '2'): continue
        who = {p[4]} | ({p[6]} if len(p) > 7 and p[6] in ('1', '2') else set()); R.append((hms(p[1]), norm(p[2]), p[3], (0 if who == {'1'} else 1 if who == {'2'} else 2, int(p[5]) if p[5].isdigit() else 0)))
    R.sort(key=lambda r: r[0]); t, s, u, x = pair_on_off(R); A.append(dict(name=os.path.basename(f)[:3], t=t, s=s, u=u, y=np.array([v[0] for v in x]), task=np.array([v[1] for v in x])))
print('real pairs', len(A), 'sessions', sum(len(a['t']) for a in A), 'events', 'shared %.3f' % np.mean(np.concatenate([a['y'] for a in A]) == 2), 'median gap %.2f s' % np.median(np.concatenate([np.diff(a['t']) for a in A])))
# ------------------------------------------------------------ SOLO
S = []; src = collections.Counter()
for f in sorted(glob.glob(D + '/single/cognitive_assessment/cognitive_assessment/data/*.txt')):
    R = []
    for l in open(f, errors='ignore'):
        p = l.split()
        if len(p) >= 3 and ':' in p[0]:
            try: R.append((hms(p[0]), norm(p[1]), p[2], 0))
            except ValueError: pass
    if len(R) > 300:
        t, s, u, _ = pair_on_off(R)
        if len(t) >= 200: S.append(dict(name='cog' + os.path.basename(f)[:-4], t=t, s=s, u=u)); src['cognitive_assessment'] += 1
for rel in ('adl_interweave', 'adl_noerror', 'adl_error'):
    G = collections.defaultdict(list)
    for f in sorted(glob.glob(f'{D}/single/{rel}/{rel}/*.csv')): G[os.path.basename(f).split('.')[0]].append(f)
    for p_, fs in G.items():
        R = []
        for f in fs:
            for l in open(f, errors='ignore'):
                p = l.strip().split(',')
                if len(p) >= 4 and ':' in p[1]:
                    try: R.append((hms(p[1]), norm(p[2]), p[3], 0))
                    except ValueError: pass
        R.sort(key=lambda r: r[0]); t, s, u, _ = pair_on_off(R)
        if len(t) >= 100: S.append(dict(name=rel + p_, t=t, s=s, u=u)); src[rel] += 1
print('single visits', len(S), dict(src), 'median events', np.median([len(a['t']) for a in S]), 'median gap %.2f s' % np.median(np.concatenate([np.diff(a['t']) for a in S])))
# ------------------------------------------------------------ SDHAR
RM = {'banho': 'bath', 'cocina': 'kitchen', 'dormitorio': 'bed', 'estudio': 'office', 'pasillo': 'hall', 'salon1': 'living', 'not_home': 'away'}
E = []; P = []
for k in range(1, 63):
    b = f'{D}/sdhar/DAY_{k}/'
    for u in (1, 2):
        g = b + f'Presences/user{u}_presence.csv'
        if os.path.exists(g): q = pd.read_csv(g); P.append(pd.DataFrame(dict(t=(pd.to_datetime(q.time, utc=True, format='mixed') - pd.Timestamp('2022-04-23', tz='UTC')).dt.total_seconds(), user=u, room=q.state.map(RM), dist=q.distance)))
    for kind, n in (('Movement', 'm'), ('Contact', 'c'), ('Vibration', 'v')):
        for g in glob.glob(b + kind + '/*.csv'):
            q = pd.read_csv(g)
            if not len(q): continue
            v = q['vibration'] if kind == 'Vibration' and 'vibration' in q else q['value'] if 'value' in q else (q['state'].astype(str) == 'on').astype(float) if 'state' in q else None
            if v is None: print('no usable column', g, list(q.columns)); continue
            E.append(pd.DataFrame(dict(t=(pd.to_datetime(q.time, utc=True, format='mixed') - pd.Timestamp('2022-04-23', tz='UTC')).dt.total_seconds(), s=os.path.basename(g)[:-4], v=v.fillna(0).astype(float))))
E = pd.concat(E).sort_values('t', kind='stable'); P = pd.concat(P).sort_values('t', kind='stable'); ev = []
for s, q in E.groupby('s'):
    v = (q.v.values > 0).astype(int); t = q.t.values; up = np.where((v == 1) & (np.r_[0, v[:-1]] == 0))[0]; dn = np.where((v == 0) & (np.r_[0, v[:-1]] == 1))[0]
    for i in up: j = dn[np.searchsorted(dn, i)] if np.searchsorted(dn, i) < len(dn) else None; ev.append((t[i], s, min(t[j] - t[i], 7200.) if j is not None else 60.))
ev.sort(); pickle.dump(dict(names=NAMES, sens=SENS, adlmr=A, solo=S, sdhar=dict(ev=ev, P={u: P[P.user == u][['t', 'room', 'dist']].reset_index(drop=True) for u in (1, 2)})), open(OUT, 'wb'))
print('household 1', len(ev), 'onsets', len(ev) / 62, 'per day', collections.Counter(e[1] for e in ev).most_common())
