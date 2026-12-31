"""Known sources in households 3 to 12, checked where the truth is known: two annotated days of one resident are overlaid at the level of the records,
the annotations are read by the same code as in households.py, and the source that the rule infers is compared with the day that caused the event.
usage: rulecheck.py rule            pairs of days and accuracy of the rule in all homes with annotations
       rulecheck.py variants        accuracy of the rule and of the stricter rule for the same pairs of days
       rulecheck.py split part n    splits of these days by Duet and four other methods (networks trained without the group of the home), shared among n processes"""
import sys, re, time, pickle, json, zipfile, collections
from lab import *
ARG = sys.argv[1:]
import prep_homes as PH
import classic as K, real as RL
LAB = DATA + 'labeled/labeled/'; RAW = DATA + 'raw/rawdata.zip'; REV = CACHE + 'extra/'
SKIP = ('Pet', 'Guest', 'Visit', 'Enter', 'Leave', 'Step_Out', 'Single_', 'Caregiver', 'Nurse', 'Mainten'); ON = ('ON', 'OPEN'); OFF = ('OFF', 'CLOSE'); GAP = 10.


def lines(home):
    """records of the annotated file with the raw annotation; homes of the first series get the numbers of the single sensors from the raw file; sensor None if there is no unique partner"""
    O = []
    for l in open(LAB + home + '.csv', errors='ignore'):
        p = l.strip().split(',')
        if len(p) < 4: continue
        try: t = PH.secs(p[0], p[1])
        except Exception: continue
        O.append((t, p[2], p[3], p[4] if len(p) > 4 else '', p[0] + p[1]))
    if home.startswith('hh'):
        T = {}; Z = zipfile.ZipFile(RAW)
        with Z.open(f'rawdata/{home}.txt') as f:
            for d, c, s, m in PH.raw_lines(f): T.setdefault(d + c, []).append((s, m))
        Q = []
        for t, s, m, a, key in O: k = [x for x in T.get(key, []) if x[1] == m]; Q.append((t, k[0][0] if len(k) == 1 else None, m, a))
        return Q, PH.translate(home)
    N = {x[1] for x in O}; return [x[:4] for x in O], {n: PH.room(n) for n in N if PH.room(n) is not None}


def label(L):
    """the reading of the annotations in households.py: begin and end enclose an uninterrupted run of records of one activity, so every record has at most one activity"""
    cur = ''; O = []
    for a in L:
        lab = cur; m = re.match(r'(.+?)="(begin|end)"', a)
        if m: lab = m.group(1); cur = lab if m.group(2) == 'begin' else ''
        elif a: lab = a
        O.append(lab)
    return O


def couple(A, B, off):
    """records of two days; the shared sensor reports only a change of the OR of both states. returns (t, sensor, message, activity, day)"""
    M = sorted([(t, 0, s, m, a) for t, s, m, a in A] + [(t + off, 1, s, m, a) for t, s, m, a in B], key=lambda q: q[0]); st = {}; O = []
    for t, d, s, m, k in M:
        if s is None or m not in ON + OFF: continue
        x = st.setdefault(s, [False, False]); was = x[0] or x[1]; x[d] = m in ON; now = x[0] or x[1]
        if was != now: O.append((t, s, m, k, d))
    return O


def rule(Q, T, names, sens, strict=False, gap=GAP):
    """the body of households.load, with the day of every onset kept. strict: an event of the other resident must itself be marked with another activity"""
    ix = {n: i for i, n in enumerate(names)}; on = {}; ev = []; R = []
    for t, s, m, a, d in Q:
        if s not in ix: continue
        R.append((t, T[s], a))
        if m in ON:
            if s not in on: on[s] = len(ev); ev.append([t, s, -1., a, d])
        elif s in on: i = on.pop(s); ev[i][2] = t - ev[i][0]
    R.sort(key=lambda q: q[0]); ev.sort(key=lambda q: q[0]); t = np.array([e[0] for e in ev]); s = np.array([ix[e[1]] for e in ev], np.int64); u = np.array([e[2] for e in ev]); u = np.where(u < 0, 60., np.clip(u, 0, 7200)); a = [e[3] for e in ev]; z = np.array([e[4] for e in ev])
    y = np.full(len(t), -1); g = np.full(len(t), -1); last = {}; st = []
    for x, r, k in R:
        if not k or k.startswith(SKIP): continue
        if k in last and x - st[last[k]][2] <= gap: q = st[last[k]]; q[2] = x; q[3].add(r)
        else: last[k] = len(st); st.append([k, x, x, {r}])
    n = 0
    for k, x0, x1, rooms in st:
        i, j = np.searchsorted(t, [x0, x1 + 1e-6]); lab = np.array([0 if a[q] == k else (1 if tuple(T[names[s[q]]]) not in rooms and not a[q].startswith(SKIP[:5]) and (a[q] or not strict) else -1) for q in range(i, j)])
        if j - i < 2 or not ((lab == 0).any() and (lab == 1).any()): continue
        free = g[i:j] < 0
        if (lab[free] == 0).any() and (lab[free] == 1).any(): y[i:j][free] = lab[free]; g[i:j][free] = np.where(lab[free] >= 0, n, -1); n += 1
    t2, s2, u2 = debounce((t, s, u)); key = {(p, q): i for i, (p, q) in enumerate(zip(t, s))}; w = np.array([key[p, q] for p, q in zip(t2, s2)]); return dict(t=t2, s=s2, u=u2, y=y[w], g=g[w], z=z[w])


def days_of(home, nmax=56):
    """days (04:00 to 04:00) with annotations"""
    Q, T = lines(home); Q = [(q[0], q[1], q[2], k) for q, k in zip(Q, label([q[3] for q in Q]))]; d = np.floor((np.array([q[0] for q in Q]) - 4 * 3600) / 86400).astype(int); D = []; i = 0
    names = sorted({q[1] for q in Q if q[1] in T and q[2] in ON + OFF}); sens = np.array([(T[n][0], T[n][1], PH.KIND['door'] if (n[0] == 'D' and n[1:].isdigit()) or ('Door' in n and not n.startswith('Bedroom')) else PH.KIND['area'] if n.startswith('MA') or n.endswith('Area') else PH.KIND['motion']) for n in names], np.int16)
    b = np.r_[0, np.where(np.diff(d) != 0)[0] + 1, len(d)]
    for i, j in zip(b[:-1], b[1:]):
        x = Q[i:j]; k0 = d[i] * 86400. + 4 * 3600
        if sum(q[1] in T and q[2] in ON for q in x) >= 150 and sum(bool(q[3]) for q in x) >= 20: D.append([(q[0] - k0, q[1], q[2], q[3]) for q in x])
    return D[:nmax], T, names, sens


def virtual(home, n=12):
    D, T, names, sens = days_of(home)
    if len(D) < 10 or len(names) > 64: return None
    r = np.random.default_rng([91, sum(map(ord, home))]); O = []
    for i in range(n): a, b = r.choice(len(D), 2, False); q = rule(couple(D[a], D[b], r.uniform(-5400, 5400)), T, names, sens); q['name'] = f'{home}v{i}'; O.append(q)
    return O, sens


def pairs(a, room):
    k = np.where(a['y'] >= 0)[0]; i, j = np.triu_indices(len(k), 1); i, j = k[i], k[j]; m = (a['g'][i] == a['g'][j]) & (room[a['s'][i]] != room[a['s'][j]]) & (a['t'][j] - a['t'][i] < 300); i, j = i[m], j[m]; return i, j, (a['t'][j] - a['t'][i] >= 60).astype(int), a['y'][i] == a['y'][j], a['z'][i] == a['z'][j]


if __name__ == '__main__' and ARG and ARG[0] == 'rule':
    H = load_homes(); d, F_ = split_homes(H.names); OUT = {}
    for h in sorted(os.path.basename(f)[:-4] for f in __import__('glob').glob(LAB + '*.csv')):
        if h not in H.names: continue
        t0 = time.time(); V = virtual(h)
        if V is None: print(h, 'too few annotated days', flush=True); continue
        O, sens = V; room = sens[:, 0].astype(int) * 10 + sens[:, 1]; C_ = np.zeros((2, 2, 2), int)       # time, inferred same, true same
        for a in O: i, j, b, p, q = pairs(a, room); np.add.at(C_, (b, p.astype(int), q.astype(int)), 1)
        ke = np.concatenate([a['y'] >= 0 for a in O]); OUT[h] = dict(count=C_, known=float(ke.mean()), group=next((f for f in range(5) if h in F_[f]), -1)); pickle.dump(V, open(REV + f'rule_{h}.pkl', 'wb'))
        acc = [[C_[v, k, k] / max(C_[v, k].sum(), 1) for k in (1, 0)] for v in (0, 1)]; print(h, 'group', OUT[h]['group'], 'known %.3f' % ke.mean(), 'pairs inferred same / different', C_.sum(2)[:, ::-1].tolist(), 'correct', np.round(acc, 3).tolist(), 'events', int(np.median([len(a['t']) for a in O])), '%.0fs' % (time.time() - t0), flush=True)
    pickle.dump(OUT, open(REV + 'rulecheck.pkl', 'wb'))

if __name__ == '__main__' and ARG and ARG[0] == 'variants':
    H = load_homes(); OUT = {}
    for h in sorted(os.path.basename(f)[:-4] for f in __import__('glob').glob(LAB + '*.csv')):
        if h not in H.names: continue
        D, T, names, sens = days_of(h)
        if len(D) < 10 or len(names) > 64: continue
        room = sens[:, 0].astype(int) * 10 + sens[:, 1]; OUT[h] = {}
        for v, kw in (('used', {}), ('stricter', dict(strict=True))):
            r = np.random.default_rng([91, sum(map(ord, h))]); C_ = np.zeros((2, 2, 2), int)
            for i in range(12): a, b = r.choice(len(D), 2, False); q = rule(couple(D[a], D[b], r.uniform(-5400, 5400)), T, names, sens, **kw); i, j, b, p, z = pairs(q, room); np.add.at(C_, (b, p.astype(int), z.astype(int)), 1)
            OUT[h][v] = C_
        print(h, {v: [np.round([c[t, k, k] / max(c[t, k].sum(), 1) for k in (1, 0)], 2).tolist() for t in (0, 1)] for v, c in OUT[h].items()}, flush=True)
    pickle.dump(OUT, open(REV + 'rulevariants.pkl', 'wb'))

if __name__ == '__main__' and ARG and ARG[0] == 'split':
    # the networks read the hour of the day, so the time of an event is counted from 4:00 as in the households; the trackers use only differences of times
    import realmix as RM
    part, parts = int(ARG[1]), int(ARG[2]); H = load_homes(); d, F_ = split_homes(H.names); CFG = setting('classic_cfg.json'); G_ = {h: f for f in range(5) for h in F_[f]}; hs = [h for h in sorted(G_) if os.path.exists(REV + f'rule_{h}.pkl')]; t0 = time.time()
    for h in hs[part::parts]:
        f1 = REV + f'rulesplit_{h}.pkl'; S = pickle.load(open(f1, 'rb')) if os.path.exists(f1) else {}
        if S.get('finished'): continue
        O, sens = pickle.load(open(REV + f'rule_{h}.pkl', 'rb')); f = G_[h]; st = [(a['t'], a['s']) for a in O]; R = np.concatenate([q(st) for q in (rhythm_from, correlogram)], -1); T = Table([h], {h: sens}, {h: R}); TB = RM.tb(H, d, F_, f); net = RM.load(CACHE + f'main/homes_{f}_0_Duet.pt'); lk = RM.load(CACHE + f'main/homes_{f}_0_Link_classifier.pt', 'Link classifier')
        for a in O[:5]:
            a = {k: (v if k == 'name' else v[:3000]) for k, v in a.items()}; S['Duet', a['name']] = RM.solve(RM.mixed(net, a, T, h, TB, 64)); S['Link classifier', a['name']] = RL.stitch(lambda W: predict(lk.split, W, T, pairs=getattr(lk, 'pairs', True)), a, T, h).astype(np.int8); todo = [n for n in ('Factorial semi-Markov', 'Hypothesis tracking', 'sMRT tracker') if (n, a['name']) not in S]
            if todo: w = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([0])), T); [S.__setitem__((n, a['name']), np.asarray(K.run(n, w, T, TB, CFG))[0].astype(np.int8)) for n in todo]; del w
        S['finished'] = True; pickle.dump(S, open(f1, 'wb')); print(h, 'group', f, '%.0fs' % (time.time() - t0), flush=True)
