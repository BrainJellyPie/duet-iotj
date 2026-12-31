"""Household 2 (CASAS Tulum), and the CASAS home Cairo, for which only the counts of known sources are given.
Known sources come from the annotated activities. While one resident is busy in a separate room (working in a bedroom or at the desk, bathing), an event in this room is his or hers and an event in any other room belongs to the other resident (days_wide).
A narrower definition also requires that the event of the other resident belongs to a second annotated activity (days); it selects the days that are scored. The two names hold only inside one such period.
usage: couples2.py label            counts of known sources and of pairs of events
       couples2.py run tulum 0 1    the days split by Duet without the semi-Markov model and by all other methods"""
import sys, re, time, pickle, json, datetime, collections
from lab import *
import classic as K, real as RL
from day import day_scores
ACMT = DATA + 'acmt/'
B = lambda a, b=0, k=0: (TYPES.index(a), b, k)
ROOMS = {'cairo': {'M001': B('office'), 'M002': B('hall'), 'M003': B('hall'), 'M004': B('bed', 2), 'M005': B('bed', 1), 'M006': B('bed', 1), 'M007': B('bed', 1), 'M008': B('bed', 1), 'M009': B('bed', 1), 'M010': B('hall'), 'M011': B('living'), 'M012': B('kitchen'), 'M013': B('living'), 'M014': B('living'), 'M015': B('entry'), 'M016': B('living'), 'M017': B('living'), 'M018': B('living'), 'M019': B('kitchen'), 'M020': B('kitchen'), 'M021': B('kitchen'), 'M022': B('kitchen'), 'M023': B('living'), 'M024': B('kitchen'), 'M025': B('other'), 'M026': B('laundry'), 'M027': B('entry')},
         'tulum': {**{f'M{i:03d}': B('living') for i in (2, 7, 8, 9, 10, 11, 12)}, **{f'M{i:03d}': B('kitchen') for i in (3, 13, 14, 15, 16)}, **{f'M{i:03d}': B('entry') for i in (4, 5)}, **{f'M{i:03d}': B('hall') for i in (1, 6, 23, 24)}, **{f'M{i:03d}': B('bed', 1) for i in (17, 28, 29, 30, 31)}, **{f'M{i:03d}': B('bed', 2) for i in (18, 19, 20, 21, 22)}, **{f'M{i:03d}': B('bath') for i in (25, 26, 27)}}}
OFFICE, BED1, BED2, BATH, KIT, LIV = B('office')[:2], B('bed', 1)[:2], B('bed', 2)[:2], B('bath')[:2], B('kitchen')[:2], B('living')[:2]
# activity -> room; the first group is carried out by one person in a separate room, the second only counts while an activity of the first group runs elsewhere
ALONE = {'cairo': {'R1_Work': OFFICE}, 'tulum': {'Work_Bedroom_1': BED1, 'Work_Bedroom_2': BED2, 'Bathing': BATH}}
OTHER = {'cairo': {'R2_Wake': BED1, 'R2_Sleep': BED1, 'R2_Take_Medicine': KIT, 'Breakfast': KIT, 'Lunch': KIT, 'Dinner': KIT, 'Laundry': B('laundry')[:2]},
         'tulum': {'Work_Bedroom_1': BED1, 'Work_Bedroom_2': BED2, 'Bathing': BATH, 'Personal_Hygiene': BATH, 'Bed_Toilet_Transition': BATH, 'Meal_Preparation': KIT, 'Wash_Dishes': KIT, 'Eating': KIT, 'Work_Table': KIT, 'Watch_TV': LIV, 'Work_LivingRm': LIV, 'Yoga': LIV}}
FILE = {'cairo': 'cairo', 'tulum': 'tulum2'}


def read(home):
    on = {}; ev = []; act = {}; I = []; names = sorted(ROOMS[home]); ix = {n: i for i, n in enumerate(names)}; t0 = datetime.datetime(2009, 1, 1, 4)
    for l in open(ACMT + FILE[home] + '.txt', errors='ignore'):
        p = l.split()
        if len(p) < 4: continue
        try: t = (datetime.datetime.fromisoformat(p[0] + ' ' + p[1]) - t0).total_seconds()
        except ValueError: continue
        if p[2] in ix:
            if p[3] == 'ON' and p[2] not in on: on[p[2]] = len(ev); ev.append([t, ix[p[2]], -1.])
            elif p[3] == 'OFF' and p[2] in on: i = on.pop(p[2]); ev[i][2] = t - ev[i][0]
        m = re.match(r'(\S+) (begin|end)', ' '.join(p[4:]))
        if m:
            if m.group(2) == 'begin': act[m.group(1)] = t
            elif m.group(1) in act: I.append((m.group(1), act.pop(m.group(1)), t))
    ev.sort(key=lambda e: e[0]); E = np.array(ev); u = np.where(E[:, 2] < 0, 60., np.clip(E[:, 2], 0, 7200)); t, s, u = debounce((E[:, 0], E[:, 1].astype(np.int64), u)); return t, s, u, np.array([ROOMS[home][n] for n in names], np.int16), I


def owners(home, t, s, sens, I):
    """y: 0 = the resident alone in the separate room, 1 = the other one, -1 = not known; g: number of the period, inside which the two names hold"""
    y = np.full(len(t), -1); g = np.full(len(t), -1); rm = [tuple(x) for x in sens[:, :2].tolist()]; R = np.array([hash(x) for x in rm])[s]; n = 0
    for k, a, b in sorted(I, key=lambda q: q[1] - q[2]):                # long periods first; an event keeps its first label
        if k not in ALONE[home]: continue
        i, j = np.searchsorted(t, [a, b + 1e-6]); room = ALONE[home][k]; c = [(OTHER[home][m], max(a, x), min(b, z)) for m, x, z in I if m in OTHER[home] and OTHER[home][m] != room and x < b and z > a]
        if not c or j - i < 4: continue
        q = np.full(j - i, -1); tt = t[i:j]; rr = R[i:j]
        for r2, x, z in c: w = (tt >= x) & (tt <= z); q[w & (rr == hash(r2))] = 1; q[w & (rr == hash(room))] = 0
        free = g[i:j] < 0
        if (q[free] == 0).any() and (q[free] == 1).any(): y[i:j][free] = q[free]; g[i:j][free] = np.where(q[free] >= 0, n, -1); n += 1
    return y, g


def days(home):
    t, s, u, sens, I = read(home); y, g = owners(home, t, s, sens, I); d = np.floor(t / 86400).astype(int); O = []
    for q in np.unique(d):
        m = d == q
        if m.sum() >= 150: O.append(dict(name=f'{home}{q}', t=t[m] - q * 86400., s=s[m], u=u[m], y=y[m], g=g[m]))
    return O, sens


def owners_wide(home, t, s, sens, I, edge=15.):
    """while one resident is busy in a separate room, an event in this room is his or hers and an event in any other room belongs to the other resident.
    The first and the last 15 s of a period are left out, since the resident may still be on the way"""
    y = np.full(len(t), -1); g = np.full(len(t), -1); R = np.array([hash(tuple(x)) for x in sens[:, :2].tolist()])[s]; n = 0
    for k, a, b in sorted(I, key=lambda q: q[1] - q[2]):
        if k not in ALONE[home] or b - a < 2 * edge: continue
        i, j = np.searchsorted(t, [a + edge, b - edge]); free = g[i:j] < 0; q = np.where(R[i:j] == hash(ALONE[home][k]), 0, 1)
        if free.any() and (q[free] == 0).any() and (q[free] == 1).any(): y[i:j][free] = q[free]; g[i:j][free] = n; n += 1
    return y, g


def days_wide(home):
    t, s, u, sens, I = read(home); y, g = owners_wide(home, t, s, sens, I); d = np.floor(t / 86400).astype(int); O = []
    for q in np.unique(d):
        m = d == q
        if m.sum() >= 150: O.append(dict(name=f'{home}{q}', t=t[m] - q * 86400., s=s[m], u=u[m], y=y[m], g=g[m]))
    return O, sens


METHODS = ['Nearest sensor', 'sMRT tracker', 'Markov, greedy', 'Hypothesis tracking', 'Factorial semi-Markov', 'Link classifier', 'Behavior cloning', 'Deep clustering', 'Conv-TasNet', 'DPRNN', 'TF-GridNet', 'Graph Transformer']
if __name__ == '__main__':
    if sys.argv[1] == 'label':
        for h in ROOMS:
            D, sens = days(h); N = sum(len(a['t']) for a in D); k = sum((a['y'] >= 0).sum() for a in D); L_ = [a for a in D if (a['y'] == 0).any() and (a['y'] == 1).any()]
            print(h, 'days', len(D), 'events', N, 'with known owner', k, '%.3f' % (k / N), 'days with both owners', len(L_), 'events per day', int(np.median([len(a['t']) for a in D])), 'periods', sum(len(np.unique(a['g'][a['g'] >= 0])) for a in D))
            P = np.zeros((3, 2), int)
            for a in D:
                for v in np.unique(a['g'][a['g'] >= 0]): w = a['g'] == v; tt = a['t'][w]; yy = a['y'][w]; i, j = np.triu_indices(len(tt), 1); b = np.digitize(tt[j] - tt[i], [0, 60, 300, 1200]) - 1; same = yy[i] == yy[j]; [np.add.at(P, (b[(b < 3) & (same == z)], z), 1) for z in (0, 1)]
            print('   pairs of events (different, same) below 1 min, 1-5, 5-20 min', P.tolist())
            D, sens = days_wide(h); rm = sens[:, 0] * 10 + sens[:, 1]; P = np.zeros((2, 3, 2), int); print('   any other room: events with known owner', sum((a['y'] >= 0).sum() for a in D), 'of', sum(len(a['y']) for a in D), 'periods', sum(len(np.unique(a['g'][a['g'] >= 0])) for a in D))
            for a in D:
                for v in np.unique(a['g'][a['g'] >= 0]):
                    w = a['g'] == v; t, y, q = a['t'][w], a['y'][w], rm[a['s'][w]]; i, j = np.triu_indices(len(t), 1); b = np.digitize(t[j] - t[i], [0, 60, 300, 1200]) - 1; same = y[i] == y[j]; far = q[i] != q[j]
                    for x, m in ((0, far), (1, ~far)):
                        for z in (0, 1): k = m & (same == bool(z)) & (b < 3); np.add.at(P[x], (b[k], z), 1)
            t, s, u, sens, I = read(h); q = [tuple(x) for x in sens[:, :2].tolist()]; print('   pairs in different rooms (two people, one)', P[0].tolist(), 'share of the events during an activity that lie in its room', {k: round(float(np.mean([q[c] == ALONE[h][k] for n, a, b in I if n == k for c in s[np.searchsorted(t, a):np.searchsorted(t, b)]])), 2) for k in ALONE[h]})
        sys.exit()
    home, part, parts = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); CFG = setting('classic_cfg.json'); D, sens = days(home); H = load_homes(); dz, F_ = split_homes(H.names); st = [(a['t'], a['s']) for a in D]; R = np.concatenate([f(st) for f in (rhythm_from, correlogram)], -1); T = Table([home], {home: sens}, {home: R}); f0 = CACHE + f'couples2_{home}_{part}.pkl'; O = pickle.load(open(f0, 'rb')) if os.path.exists(f0) else {}; t0 = time.time(); D = [a for a in D if (a['y'] == 0).any() and (a['y'] == 1).any()]
    for f in range(5):       # every day is split by the networks of one fold; the folds take turns
        S = [a for i, a in enumerate(D) if i % 5 == f and (i // 5) % parts == part]
        if not S or all((n, a['name']) in O for a in S for n in ['Duet'] + METHODS): continue
        TB = K.solo_table(H, dz + [h for i, q in enumerate(F_) if i != f for h in q])
        for n in ['Duet'] + METHODS:
            if all((n, a['name']) in O for a in S): continue
            if n in K.CLASSIC:
                for a in S: O[n, a['name']] = np.asarray(K.run(n, feats(dict(t=a['t'][None], s=a['s'][None], u=a['u'][None], y=a['y'][None], h=np.array([0])), T), T, TB, CFG))[0].astype(np.int8)
                continue
            net = M.make(n); net.load_state_dict(torch.load(CACHE + ('main/homes_%d_0_%s.pt' % (f, n.replace(' ', '_'))))); net.eval()
            for a in S:
                if n == 'Duet': q = day_scores(net, a, T, home, n=min(L, len(a['t'])), step=64, far=-6.); O[n, a['name']] = M.C.min_risk(M.C.sample(*q, 300, 0), M.C.viterbi(*q)[1][None].astype(np.int8), 60)[0].astype(np.int8)
                else: O[n, a['name']] = RL.stitch(lambda W: predict(net.split, W, T, pairs=getattr(net, 'pairs', True)), a, T, home).astype(np.int8)
        print(home, part, 'fold', f, len(S), 'days %.0fs' % (time.time() - t0), flush=True); pickle.dump(O, open(CACHE + f'couples2_{home}_{part}.pkl', 'wb'))
