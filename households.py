"""Households 3 to 12: ten CASAS homes with two residents (Zenodo 15708568) whose annotators marked the events that belong to an activity.
Known sources: while one resident carries out an activity A, the events marked A belong to this resident. An event in another room that lies between two records marked A at most GAP seconds apart belongs to the other resident,
because the first one was in the room of A immediately before and after it. All other events have no known source. The two names hold only inside one such stretch.
usage: households.py label             counts of known sources for limits of 10, 30, and 60 s, in the ten homes and in 14 homes with one resident
       households.py run home,home     at most 20 days per home, split by Duet without the semi-Markov model and by all other methods"""
import sys, re, time, pickle, json, datetime, zipfile, collections
from lab import *
import classic as K, real as RL
from day import day_scores
import prep_homes as PH
TWO = ['hh107', 'hh121', 'rw104', 'rw110', 'tm004', 'ihs06', 'ihs08', 'ihs09', 'mn50', 'mn83']; LAB = DATA + 'labeled/labeled/'; RAW = DATA + 'raw/rawdata.zip'
SKIP = ('Pet', 'Guest', 'Visit', 'Enter', 'Leave', 'Step_Out', 'Single_', 'Caregiver', 'Nurse', 'Mainten'); ON = ('ON', 'OPEN'); OFF = ('OFF', 'CLOSE')


def records(home):
    """records of the annotated file: time (s), sensor name, message, activity or ''; homes of the first series carry the numbers of the single sensors only in the raw file"""
    O = []; cur = ''
    for l in open(LAB + home + '.csv', errors='ignore'):
        p = l.strip().split(',')
        if len(p) < 4: continue
        try: t = PH.secs(p[0], p[1])
        except Exception: continue
        a = p[4] if len(p) > 4 else ''; m = re.match(r'(.+?)="(begin|end)"', a); lab = cur
        if m: lab = m.group(1); cur = lab if m.group(2) == 'begin' else ''
        elif a: lab = a
        O.append((t, p[2], p[3], lab, p[0] + p[1]))
    if home.startswith('hh'):
        T = {}; Z = zipfile.ZipFile(RAW)
        with Z.open(f'rawdata/{home}.txt') as f:
            for d, c, s, m in PH.raw_lines(f): T.setdefault(d + c, []).append((s, m))
        Q = []; miss = 0
        for t, s, m, a, key in O:
            k = [x for x in T.get(key, []) if x[1] == m]
            if len(k) == 1: Q.append((t, k[0][0], m, a))
            else: miss += 1
        print(home, 'records without a unique partner in the raw file', miss, 'of', len(O)); return Q, PH.translate(home)
    N = {x[1] for x in O}; return [x[:4] for x in O], {n: PH.room(n) for n in N if PH.room(n) is not None}


def load(home, gap=30., strict=False):
    Q, T = records(home); on = {}; ev = []; R = []
    for t, s, m, a in Q:
        if s not in T or m not in ON + OFF: continue
        R.append((t, T[s], a))
        if m in ON:
            if s not in on: on[s] = len(ev); ev.append([t, s, -1., a])
        elif s in on: i = on.pop(s); ev[i][2] = t - ev[i][0]
    R.sort(key=lambda q: q[0]); ev.sort(key=lambda q: q[0]); names = sorted({e[1] for e in ev}); ix = {n: i for i, n in enumerate(names)}
    sens = np.array([(T[n][0], T[n][1], PH.KIND['door'] if (n[0] == 'D' and n[1:].isdigit()) or ('Door' in n and not n.startswith('Bedroom')) else PH.KIND['area'] if n.startswith('MA') or n.endswith('Area') else PH.KIND['motion']) for n in names], np.int16)
    t = np.array([e[0] for e in ev]); s = np.array([ix[e[1]] for e in ev], np.int64); u = np.array([e[2] for e in ev]); u = np.where(u < 0, 60., np.clip(u, 0, 7200)); a = [e[3] for e in ev]
    # stretches: records with the same activity, at most `gap` apart
    y = np.full(len(t), -1); g = np.full(len(t), -1); last = {}; st = []
    for x, r, k in R:
        if not k or k.startswith(SKIP): continue
        if k in last and x - st[last[k]][2] <= gap: q = st[last[k]]; q[2] = x; q[3].add(r); q[4].append(x)
        else: last[k] = len(st); st.append([k, x, x, {r}, [x]])
    n = 0
    for k, x0, x1, rooms, X in st:
        i, j = np.searchsorted(t, [x0, x1 + 1e-6]); lab = np.array([0 if a[q] == k else (1 if tuple(T[names[s[q]]]) not in rooms and not a[q].startswith(SKIP[:5]) and (a[q] or not strict) else -1) for q in range(i, j)])
        if j - i < 2 or not ((lab == 0).any() and (lab == 1).any()): 
            LONE.append((lab == 0).sum()) if j > i else None
            continue
        free = g[i:j] < 0
        if (lab[free] == 0).any() and (lab[free] == 1).any(): y[i:j][free] = lab[free]; g[i:j][free] = np.where(lab[free] >= 0, n, -1); n += 1
    t2, s2, u2 = debounce((t, s, u)); key = {(p, q): i for i, (p, q) in enumerate(zip(t, s))}; w = np.array([key[p, q] for p, q in zip(t2, s2)]); y, g = y[w], g[w]; d = np.floor((t2 - 4 * 3600) / 86400).astype(int); D = []
    for q in np.unique(d):
        m = d == q
        if m.sum() >= 150: D.append(dict(name=f'{home}{q}', t=t2[m] - (q * 86400. + 4 * 3600), s=s2[m], u=u2[m], y=y[m], g=g[m]))
    return D, sens


LONE = []


def pairs(D, sens, different=True):
    P = np.zeros((3, 2), int); rm = sens[:, 0] * 10 + sens[:, 1]
    for a in D:
        for v in np.unique(a['g'][a['g'] >= 0]):
            w = a['g'] == v; tt = a['t'][w]; yy = a['y'][w]; r = rm[a['s'][w]]; i, j = np.triu_indices(len(tt), 1); b = np.digitize(tt[j] - tt[i], [0, 60, 300, 1200]) - 1; same = yy[i] == yy[j]; ok = (b < 3) & (~different | (r[i] != r[j])) if not different else (b < 3) & (r[i] != r[j]); [np.add.at(P, (b[ok & (same == z)], z), 1) for z in (0, 1)]
    return P


if __name__ == '__main__' and sys.argv[1] == 'label':
    for gap in (10., 30., 60.):
        print('GAP', gap)
        for h in TWO + ['hh101', 'hh103', 'hh112', 'hh123', 'rw101', 'rw105', 'rw106', 'tm001', 'tm009', 'tm019', 'ihs07', 'ihs11', 'mn57', 'mn82']:
            LONE.clear(); D, sens = load(h, gap); Y = np.concatenate([a['y'] for a in D]); n1 = (Y == 1).sum(); n0 = (Y == 0).sum() + sum(LONE); print(f'  {h:6s} {"two" if h in TWO else "one"}  days {len(D):3d} events {len(Y):6d}  marked {n0:6d}  events assigned to a second person {n1:6d}  per marked event {n1 / max(n0, 1):.4f}  pairs in different rooms (two people, one) {pairs(D, sens).tolist()}  sensors {len(sens)}', flush=True)

GAP = 10.      # chosen from the label counts alone (highest ratio between homes with two residents and homes with one)
METHODS = ['Nearest sensor', 'sMRT tracker', 'Markov, greedy', 'Hypothesis tracking', 'Factorial semi-Markov', 'Link classifier', 'Behavior cloning', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet', 'Graph Transformer']


def chosen(D, n=20): D = [a for a in D if (a['y'] == 0).any() and (a['y'] == 1).any()]; return D if len(D) <= n else [D[i] for i in np.linspace(0, len(D) - 1, n).round().astype(int)]


if __name__ == '__main__' and sys.argv[1] == 'run':
    CFG = setting('classic_cfg.json'); H = load_homes(); dz, F_ = split_homes(H.names)
    for home in sys.argv[2].split(','):
        f0 = CACHE + f'extra/household_{home}.pkl'; O = pickle.load(open(f0, 'rb')) if os.path.exists(f0) else {}; D, sens = load(home, GAP); st = [(a['t'], a['s']) for a in D]; R = np.concatenate([f(st) for f in (rhythm_from, correlogram)], -1); T = Table([home], {home: sens}, {home: R}); E = chosen(D); t0 = time.time(); O['data'] = (E, sens)
        for f in range(5):       # the networks of the five groups take turns over the days
            S = [a for i, a in enumerate(E) if i % 5 == f]
            if not S or all((n, a['name']) in O for a in S for n in ['Duet'] + METHODS): continue
            TB = K.solo_table(H, dz + [h for i, q in enumerate(F_) if i != f for h in q])
            for a in S:          # the trackers share the features of a day
                w = feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([0])), T)
                for n in METHODS:
                    if n in K.CLASSIC: O[n, a['name']] = np.asarray(K.run(n, w, T, TB, CFG))[0].astype(np.int8)
                del w
            for n in ['Duet'] + METHODS:
                if n in K.CLASSIC: continue
                net = M.make(n); net.load_state_dict(torch.load(CACHE + ('main/homes_%d_0_%s.pt' % (f, n.replace(' ', '_'))))); net.eval()
                for a in S:
                    if n == 'Duet': q = day_scores(net, a, T, home, n=min(L, len(a['t'])), step=64, far=-6.); O[n, a['name']] = M.C.min_risk(M.C.sample(*q, 300, 0), M.C.viterbi(*q)[1][None].astype(np.int8), 60)[0].astype(np.int8)
                    else: O[n, a['name']] = RL.stitch(lambda W: predict(net.split, W, T, pairs=getattr(net, 'pairs', True)), a, T, home).astype(np.int8)
            pickle.dump(O, open(f0, 'wb'))
        print(home, len(E), 'days of', len(D), 'median events', int(np.median([len(a['t']) for a in E])), '%.0fs' % (time.time() - t0), flush=True)
