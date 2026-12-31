"""Household 1: moves between rooms and kitchen visits per hour, counted from the split of the anonymous log and compared with the rooms that the wristbands report. usage: bands.py test"""
import sys
from lab import *
import real as RL
raw, _ = load_apartment(); D, sens = RL.sdhar(raw); MX = pickle.load(open(CACHE + 'extra/mix_h1.pkl', 'rb')); g = [RL.beacon_grid(raw['sdhar']['P'][k]) for k in (1, 2)]; room = sens[:, 0].astype(int); E = [a for i, a in enumerate(D) if (i % 3 == 0) == (sys.argv[1] == 'dev')]; print(len(E), 'days', sum((0, a['name']) in MX for a in E), 'with splits')
KEEP = [k for k in MX if not str(k[0]).startswith('homes')]; seeds = sorted({k[0] for k in MX if not str(k[0]).startswith('homes')})
def runs(o, m):
    """room sequence of a resident without gaps in the reception; stays shorter than m steps of 5 s are left out"""
    z = o[o >= 0]
    if not len(z): return z
    c = np.r_[0, np.where(np.diff(z))[0] + 1, len(z)]; v, n = z[c[:-1]], np.diff(c); v = v[n >= m]; return v[np.r_[True, v[1:] != v[:-1]]] if len(v) else v
def count(t, r, y):
    mv = kv = 0
    for v in np.unique(y):
        a, q = t[y == v], r[y == v]; ch = q[1:] != q[:-1]; mv += ch.sum(); kv += (np.r_[True, ch | (np.diff(a) > 900)] & (q == 2)).sum() if len(q) else 0
    return mv, kv
R = []
for a in E:
    q = int(a['name'][3:]); base = q * 86400. - 2 * 3600 + 4 * 3600
    for h in range(24):
        i = int((base + h * 3600) / 5); o = [x[0][i:i + 720] for x in g]; w = [x[1][i:i + 720] for x in g]
        if min(len(o[0]), len(o[1])) < 720 or min(((o[k] >= 0) & w[k]).mean() for k in (0, 1)) < .7 or max((o[k] == 6).mean() for k in (0, 1)) > .1: continue
        m = (a['t'] >= h * 3600) & (a['t'] < (h + 1) * 3600)
        if m.sum() < 10: continue
        t, r = a['t'][m], room[a['s'][m]]; row = [q, h]
        for mm in (3, 6, 12): s = [runs(o[k], mm) for k in (0, 1)]; row += [sum(max(len(x) - 1, 0) for x in s), sum((x == 1).sum() for x in s)]
        row += [m.sum(), *count(t, r, np.zeros(m.sum(), int))]; row += list(np.mean([count(t, r, MX[s, a['name']][m]) for s in seeds], 0)); R.append(row)
R = np.array(R, float); print(len(R), 'hours; mean', R.mean(0).round(1)); from scipy.stats import spearmanr
for nm, (i, one, du) in {'moves': (0, 9, 11), 'kitchen visits': (1, 10, 12)}.items():
    for j, mm in enumerate((15, 30, 60)): tr = R[:, 2 + 2 * j + i]; f = lambda x: 'corr %.3f rank %.3f  error after a constant factor %.2f raw error %.2f' % (np.corrcoef(x, tr)[0, 1], spearmanr(x, tr)[0], np.abs(x * tr.sum() / x.sum() - tr).mean(), np.abs(x - tr).mean()); print(nm, 'stays of', mm, 's | mean %.1f' % tr.mean(), '\n   one resident', f(R[:, one]), '\n   Duet        ', f(R[:, du]))
from scipy.stats import wilcoxon
rng = np.random.default_rng(0); days = np.unique(R[:, 0]); print(len(days), 'days with such hours')
for nm, (i, one, du) in {'moves': (0, 9, 11), 'kitchen visits': (1, 10, 12)}.items():
    for j, mm in enumerate((15, 30, 60)):
        tr = R[:, 2 + 2 * j + i]; a, b = (np.array([np.abs(R[R[:, 0] == d][:, c] - tr[R[:, 0] == d]).mean() for d in days]) for c in (one, du)); k = rng.integers(0, len(days), (10000, len(days))); q = (b - a)[k].mean(1); print(nm, mm, 's: per day one resident %.2f Duet %.2f change %.2f [%.2f, %.2f] p %.1e' % (a.mean(), b.mean(), (b - a).mean(), *np.percentile(q, [2.5, 97.5]), wilcoxon(a, b)[1]))
