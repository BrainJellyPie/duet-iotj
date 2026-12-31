"""CASAS homes with one resident -> cache/homes.pkl
Every home becomes a list of days; a day is (onset in seconds after 4:00, sensor index, ON time in seconds).
hh*, aruba, navan, and mv001 come from the raw files with the original sensor numbers and the published translation files;
the other homes come from the labeled files, whose sensor names already denote single sensors.
usage: prep_homes.py"""
import zipfile, glob, os, re, pickle, collections
import numpy as np
from data import DATA, CACHE

RAW, LAB, TRA, OUT = DATA + 'raw', DATA + 'labeled', DATA + 'translate', CACHE + 'homes.pkl'
TYPES = ['bath', 'bed', 'kitchen', 'living', 'office', 'dining', 'hall', 'entry', 'laundry', 'other']
TI = {k: i for i, k in enumerate(TYPES)}
KIND = {'motion': 0, 'area': 1, 'door': 2}
# single-resident homes only (resident counts from the Zenodo record 15708568)
SINGLE_RAW = ['hh%d' % i for i in list(range(101, 107)) + list(range(108, 121)) + [122, 123, 125, 126, 127, 128, 129, 130]] + ['aruba', 'navan', 'mv001']
SINGLE_LAB = ['rw101', 'rw103', 'rw105', 'rw106', 'rw107', 'ihs07', 'ihs11', 'mn57', 'mn77', 'mn82'] + \
             ['tm%03d' % i for i in list(range(1, 4)) + list(range(5, 12)) + list(range(13, 23)) + [26, 29, 32] + list(range(35, 44))]
RULES = [('Bathroom', 'bath'), ('Bath', 'bath'), ('Toilet', 'bath'), ('Shower', 'bath'), ('GuestRoom', 'bed'), ('Guest', 'bed'), ('Bedroom', 'bed'), ('Bed', 'bed'), ('Closet', 'bed'),
         ('Kitchen', 'kitchen'), ('Stove', 'kitchen'), ('Refrig', 'kitchen'), ('Sink', 'kitchen'), ('LivingRoom', 'living'), ('Livingroom', 'living'), ('Lounge', 'living'), ('Chair', 'living'),
         ('Couch', 'living'), ('Recliner', 'living'), ('TV', 'living'), ('Family', 'living'), ('Loft', 'living'), ('DiningRoom', 'dining'), ('Diningroom', 'dining'), ('Dining', 'dining'),
         ('Office', 'office'), ('WorkArea', 'office'), ('Desk', 'office'), ('Den', 'office'), ('Study', 'office'), ('Hall', 'hall'), ('Stairs', 'hall'), ('Entry', 'entry'), ('OutsideDoor', 'entry'),
         ('MainDoor', 'entry'), ('MainEntry', 'entry'), ('FrontDoor', 'entry'), ('BackDoor', 'entry'), ('Laundry', 'laundry'), ('Basement', 'other'), ('Garage', 'other'), ('OtherRoom', 'other')]
SKIP = ('Temp', 'Light', 'Batt', 'BAT', 'LL', 'LS', 'Ignore')


def room(name):
    if any(k in name for k in SKIP): return None
    for k, v in RULES:
        if name.startswith(k):
            m = re.match(k + r'(?:room|Room)?([A-E])(?=[A-Z]|$)', name)
            return TI[v], (ord(m.group(1)) - 64 if m else 0)
    for k, v in RULES:
        if k in name: return TI[v], 0
    return None


def translate(h):
    """raw sensor id -> (room type, room letter). The third column refines the second (LivingRoom / Hall -> hall)."""
    T = {}
    for l in open(os.path.join(TRA, h + '.translate')):
        p = l.split()
        if len(p) >= 2 and p[1] != 'Ignore':
            r = room(p[1])
            if len(p) >= 3 and p[2] in ('Hall', 'Hallway') and r and TYPES[r[0]] in ('living', 'bed', 'kitchen', 'office', 'dining'): r = (TI['hall'], 0)
            if r: T[p[0]] = r
    return T


def secs(d, t, cache={}):
    if d not in cache:
        y, m, dd = d.split('-'); import datetime
        cache[d] = datetime.date(int(y), int(m), int(dd)).toordinal() * 86400.
    h, m, s = t.split(':')
    return cache[d] + int(h) * 3600 + int(m) * 60 + float(s)


def build(lines, lookup, start=None, maxdays=75, skipdays=0):
    """pair ON with the next OFF of the same sensor; returns names, days"""
    ev = []; on = {}; first = None
    for d, t, s, m in lines:
        if m not in ('ON', 'OFF', 'OPEN', 'CLOSE'): continue
        if s not in lookup: continue
        try: x = secs(d, t)
        except Exception: continue
        if first is None: first = x
        if x < first + skipdays * 86400: continue
        if x > first + (skipdays + maxdays) * 86400: break
        if m in ('ON', 'OPEN'):
            if s not in on: on[s] = len(ev); ev.append([x, s, -1.])
        elif s in on:
            i = on.pop(s); ev[i][2] = x - ev[i][0]
    if not ev: return None
    names = sorted({e[1] for e in ev}); ix = {n: i for i, n in enumerate(names)}
    t = np.array([e[0] for e in ev]); s = np.array([ix[e[1]] for e in ev]); u = np.array([e[2] for e in ev]); u = np.where(u < 0, 60., np.clip(u, 0, 7200))
    o = np.argsort(t, kind='stable'); t, s, u = t[o], s[o], u[o]; day = np.floor((t - 4 * 3600) / 86400).astype(int); D = []
    for k in np.unique(day):
        q = day == k
        if q.sum() >= 150: D.append((t[q] - (k * 86400. + 4 * 3600), s[q].astype(np.int16), u[q].astype(np.float32)))
    return names, D


def raw_lines(f):
    for l in f:
        p = l.decode(errors='ignore').split()
        if len(p) >= 4: yield p[0], p[1], p[2], p[3]


def lab_lines(f):
    for l in f:
        p = l.rstrip('\n').split(',')
        if len(p) >= 4: yield p[0], p[1], p[2], p[3]


if __name__ == '__main__':
    os.makedirs(CACHE, exist_ok=True); out = {}; z = zipfile.ZipFile(os.path.join(RAW, 'rawdata.zip'))
    for h in SINGLE_RAW + SINGLE_LAB:
        try:
            if h in SINGLE_RAW:
                T = translate(h)
                with z.open(f'rawdata/{h}.txt') as f: r = build(raw_lines(f), T, skipdays=7)
            else:
                g = glob.glob(os.path.join(LAB, '**', h + '.csv'), recursive=True)
                if not g: print(h, 'no labeled file'); continue
                T = {}
                class L(dict):
                    def __contains__(s, k):
                        if k not in T: T[k] = room(k)
                        return T[k] is not None
                with open(g[0], errors='ignore') as f: r = build(lab_lines(f), L())
        except KeyError as e: print(h, 'missing', e); continue
        if r is None: print(h, 'empty'); continue
        names, D = r; D = D[:56]
        S = np.array([(T[n][0], T[n][1], KIND['door'] if (n[0] == 'D' and n[1:].isdigit()) or 'Door' in n and h not in SINGLE_RAW and n != 'BedroomADoor' and not n.startswith('Bedroom') else KIND['area'] if n.startswith('MA') or n.endswith('Area') else KIND['motion']) for n in names], np.int16)
        ok = len(D) >= 10
        print(h, 'days', len(D), 'sensors', len(names), 'events/day %.0f' % np.median([len(d[0]) for d in D]) if D else '', 'types', dict(collections.Counter(TYPES[a] for a in S[:, 0])), '' if ok else 'DROPPED', flush=True)
        if ok: out[h] = dict(names=names, sens=S, days=D)
    pickle.dump(out, open(OUT, 'wb')); print(len(out), 'homes', sum(len(v['days']) for v in out.values()), 'days', sum(len(d[0]) for v in out.values() for d in v['days']), 'events')
