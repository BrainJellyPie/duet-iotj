"""Figure 2: an anonymous log, its split on the floor plan and in time, and the succession statistic."""
from figlib import *
D = data(2); p = D['plan']; P = np.array(p['P'], float); S = np.array(p['s']); Y = np.array(p['truth']); Q = np.array(p['duet']); known = np.array(p['known'], bool)
f = Sheet(2.70); g = np.random.default_rng(2); PER = ((INDIGO, 'o'), (OCHRE, 's'))
pw = 2.07; ph = pw * 834 / 1290; top = f.h - .165; y0 = top - ph; X0 = (.02, (W - pw) / 2, W - .02 - pw)


def plan(ax):
    ax.set_xlim(-6, 1284); ax.set_ylim(832, -2); ax.set_aspect('equal'); ax.axis('off')
    for a, b, c, d, k in ((17, 17, 613, 797, '#fbf7ec'), (613, 545, 1120, 707, '#fbf0e8'), (613, 172, 1080, 312, '#f3f5f7'), (1080, 17, 1260, 312, '#f0f5f1'), (630, 17, 1080, 167, '#f6f6f4'), (1055, 322, 1260, 522, '#f4f1f7')): ax.add_patch(Rectangle((a, b), c - a, d - b, fc=k, ec='none', zorder=0))
    for x in np.linspace(665, 1045, 11): ax.plot([x, x], [17, 160], color='#cdd1d6', lw=.45, zorder=1)
    for a, b, c, d in ((625, 317, 920, 432), (630, 432, 930, 542), (630, 707, 1115, 797), (1120, 692, 1260, 797)): ax.add_patch(Rectangle((a, b), c - a, d - b, fc='#efede7', ec='#c2bdaf', lw=.45, zorder=1))
    for a, b in ((742, 730), (742, 768), (784, 730), (784, 768)): ax.add_patch(Circle((a, b), 14, fc='none', ec='#9c9788', lw=.45, zorder=2))
    for x in (905, 962): ax.add_patch(FancyBboxPatch((x, 722), 46, 48, boxstyle='round,pad=0,rounding_size=8', fc='white', ec='#9c9788', lw=.45, zorder=2))
    w = lambda *q: ax.plot(q[0::2], q[1::2], color='#6a707a', lw=1.35, solid_capstyle='butt', zorder=3)
    w(17, 17, 1260, 17, 1260, 147); w(1260, 297, 1260, 797, 17, 797, 17, 9); w(620, 17, 620, 167); w(620, 312, 620, 552); w(620, 707, 620, 797); w(757, 167, 1080, 167); w(1055, 317, 1055, 370); w(1055, 470, 1055, 522, 1260, 522); w(1055, 317, 1260, 317); w(1120, 797, 1120, 692)
    th = np.linspace(0, np.pi / 2, 30); ax.plot(1260 - 150 * np.sin(th), 297 - 150 * np.cos(th), color='#b9b4a6', lw=.55, zorder=2)


def path(ax, idx, c, lw, al):
    s = S[idx]; pts = P[s] + g.normal(0, 13, (len(s), 2))
    for u, v in zip(pts[:-1], pts[1:]):
        if np.hypot(*(u - v)) < 25: continue
        d = v - u; m = (u + v) / 2 + np.array([-d[1], d[0]]) * g.normal(0, .12); ax.add_patch(PathPatch(Path([u, m, v], [1, 3, 3]), fc='none', ec=c, lw=lw, alpha=al, zorder=5, capstyle='round'))
def dots(ax, parts):
    """marker area grows with the events of a sensor; at a shared sensor the smaller marker lies on top"""
    N = [np.bincount(S[i], minlength=len(P)) for i, *_ in parts]
    for k in range(len(P)):
        for j in sorted(range(len(parts)), key=lambda j: -N[j][k]):
            if N[j][k]: ax.scatter(P[k, 0], P[k, 1], s=(6 + 4.9 * N[j][k]) * (1 if parts[j][2] == 'o' else .8), marker=parts[j][2], fc=tint(parts[j][1], .18), ec='white', lw=.55, zorder=7 + sum(N[i][k] > N[j][k] for i in range(len(parts))) * .1)


AX = [f.ax(x, y0, pw, ph) for x in X0]; [plan(a) for a in AX]
path(AX[0], np.arange(len(Y)), '#6f757f', .5, .42); dots(AX[0], [(np.arange(len(Y)), '#7b828d', 'o')])
for a, b, t in ((150, 760, 'living'), (1012, 578, 'kitchen'), (845, 92, 'stairs'), (1172, 245, 'entry')): AX[0].text(a, b, t, fontsize=FS['x'], color='#6d6450', ha='center', va='center', zorder=9, style='italic', path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
for v, (c, m) in enumerate(PER): i = np.where(Y == v)[0]; path(AX[1 + v], i, c, .7, .5); dots(AX[1 + v], [(i, c, m)])
yt = f.h - .118
for x, l, t in zip(X0, 'abc', ('Anonymous log', 'Events of participant 1', 'Events of participant 2')): f.title(x, yt, l, t)
for i, t in enumerate(('=', '+')): f.text((X0[i] + pw + X0[i + 1]) / 2, y0 + ph / 2 - .06, t, fontsize=17, fontweight='semibold', color=SLATE, ha='center')
# ---- d: a virtual couple in time
d = D['couple']; t, u = arr(d['t']), arr(d['on']); rm = np.array(d['room']); yy = np.array(d['truth']); pr = np.array(d['duet']); hide = np.array(d['hides']) > 0; R = [int(k) for k in d['rooms']]; pos = {k: i for i, k in enumerate(R)}; n = len(R)
yb = y0 - .150; h = yb - .055 - BM; ax = f.ax(.50, BM, 3.34, h)
for j in range(n): ax.axhspan(j - .5, j + .5, fc='#f8f5ee' if j % 2 else 'white', ec='none', zorder=0)
for z in range(len(t)): ax.add_patch(Rectangle((t[z], pos[rm[z]] + (.04 if yy[z] == 0 else -.38)), max(u[z], .12), .34, fc=(INDIGO, OCHRE)[yy[z]], ec='none', zorder=3))
ax.scatter(t[hide] + .1, [pos[x] for x in rm[hide]], s=11, fc='white', ec=CARMINE, lw=.8, zorder=5); e = np.r_[t[1:], t[-1] + .3]
for z in range(len(t)): ax.add_patch(Rectangle((t[z], n - .36), e[z] - t[z], .84, fc=(INDIGO, OCHRE)[yy[z]], ec='none', zorder=3))
ax.set_ylim(-.55, n + .6); ax.set_xlim(-.2, t[-1] + .3); ax.set_yticks(list(range(n)) + [n + .06]); ax.set_yticklabels([d['rooms'][str(k)] for k in R] + ['source']); ax.tick_params(axis='y', length=0); ax.set_xlabel('time (min)'); ax.spines['left'].set_visible(False); ax.xaxis.grid(True, color=GRID, lw=.45, zorder=0); ax.set_axisbelow(True)
f.title(.02, yb, 'd', 'Virtual couple'); f.keys(3.84, yb, [('s', INDIGO, False, 'day A'), ('s', OCHRE, False, 'day B'), ('o', CARMINE, True, 'masks an event')])
# ---- e: home rhythm
M = np.array(D['rhythm'], float); ax = f.ax(4.26, BM, h, h); im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=3.2, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('next sensor', labelpad=1.5); ax.set_ylabel('first sensor', labelpad=1.5); [s.set(visible=True, linewidth=.5) for s in ax.spines.values()]
cb = f.ax(4.26 + h + .05, BM, .06, h); cb.imshow(np.linspace(0, 3.2, 200)[:, None], cmap=SEQ, vmin=0, vmax=3.2, extent=[0, 1, 0, 3.2], origin='lower', aspect='auto'); cb.set_xticks([]); cb.yaxis.tick_right(); cb.set_yticks(np.log([1, 3, 10])); cb.set_yticklabels(['1', '3', '10']); cb.set_ylabel('times chance', labelpad=.2); cb.yaxis.set_label_position('right'); [s.set(visible=True, linewidth=.5) for s in cb.spines.values()]
f.title(4.02, yb, 'e', 'Succession statistic')
# ---- f: two entries by delay
q = D['delay']; x = arr(q['sec']); ax = f.ax(6.00, BM, 1.13, h)
for k, c, m, ls in (('next', INDIGO, 'o', '-'), ('far', OCHRE, 's', '-')): ax.plot(x, arr(q[k]), color=c, lw=1.4, marker=m, ms=3.2, mec='white', mew=.4, ls=ls, zorder=4)
ax.axhline(1, color=CARMINE, lw=.8, ls=(0, (3, 2))); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100']); ax.minorticks_off(); ax.set_yticks([.1, 1, 10]); ax.set_yticklabels(['0.1', '1', '10']); ax.set_ylim(.1, 40); ax.set_xlabel('delay (s)'); ax.set_ylabel('times chance')
ax.text(4.2, 9, 'adjacent sensor', color=INDIGO, fontsize=FS['x']); ax.text(4.2, .20, 'distant room', color=dark(OCHRE, .3), fontsize=FS['x']); ax.text(560, .52, 'chance', color=CARMINE, fontsize=FS['x'], ha='right', va='center')
f.title(5.60, yb, 'f', 'Statistic by delay')
fig = f.save('fig2')
