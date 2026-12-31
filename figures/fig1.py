"""Figure 1: the method on one canvas, in units of 0.01 inch. No result and no experimental setting."""
from figlib import *
from matplotlib.lines import Line2D
f = Sheet(2.74); X, Y = W * 100, f.h * 100; ax = f.fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off'); g = np.random.default_rng(4)
T1, T2, T3 = 8.4, 7.2, 7.0
RC = ['#7d6fa3', '#5f92b3', '#bf6d48', '#cba452', '#64846f']         # bed, bath, kitchen, living, door


def box(x, y, w, h, c, k=.9, lw=.8, r=4, z=1): ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc=tint(c, k), ec=c, lw=lw, zorder=z))
def txt(x, y, s, size=T3, c=INK, ha='center', va='center', w='normal', z=20, **k): return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)
def head(x, n, s, c, y=None): y = Y - 13 if y is None else y; ax.add_patch(Circle((x, y), 5.4, fc='white', ec=c, lw=1, zorder=20)); txt(x, y, str(n), 7, dark(c, .1), w='bold'); txt(x + 8.8, y, s, T1, dark(c, .25), ha='left', w='semibold')
def arrow(p, q, c=SLATE, lw=1.1, z=12, r=0, ms=7, ls='-'): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, zorder=z, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={r}', linestyle=ls, joinstyle='miter'))
def route(P, c=SLATE, lw=1.1, z=12, r=5, ms=7, ls='-', tip=True):
    """orthogonal route with rounded corners"""
    P = [np.array(p, float) for p in P]; V, C = [P[0]], [Path.MOVETO]
    for a, b, d in zip(P[:-2], P[1:-1], P[2:]): u = (b - a) / np.linalg.norm(b - a); v = (d - b) / np.linalg.norm(d - b); q = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(d - b) / 2); V += [b - u * q, b, b + v * q]; C += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    d = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]); V.append(P[-1] - d * (4 if tip else 0)); C.append(Path.LINETO); ax.add_patch(PathPatch(Path(V, C), fc='none', ec=c, lw=lw, zorder=z, ls=ls, capstyle='round'))
    if tip: arrow(P[-1] - d * 5, P[-1], c, lw, z, ms=ms)
def curve_(p, q, c, lw=.9, a=.75, z=11, k=.55, tip=False):
    p, q = np.array(p, float), np.array(q, float); u = np.array([(q - p)[0] * k, 0]); ax.add_patch(PathPatch(Path([p, p + u, q - u, q], [1, 4, 4, 4]), fc='none', ec=c, lw=lw, alpha=a, zorder=z, capstyle='round'))
    if tip: ax.add_patch(Circle(q, 1.3, fc=c, ec='white', lw=.35, zorder=z + 1))


# ---- two single-resident days as sensor states, then their logical OR
def solo(seed):
    r = np.random.default_rng(seed); t = 0; o = []; k = r.integers(5); P = np.array([[.35, .3, .1, .15, .1], [.45, .2, .15, .1, .1], [.05, .1, .4, .35, .1], [.1, .1, .3, .35, .15], [.15, .1, .3, .35, .1]])
    while t < 97: d = r.uniform(2.2, 6.5); o.append((t, k, min(d, 100 - t))); t += d * r.uniform(.8, 1.7) + r.exponential(1.2); k = r.choice(5, p=P[k])
    return o
S1, S2 = solo(11), solo(23)
def strip(x, y, w, h, ev, c):
    for k in range(5): ax.add_patch(Rectangle((x, y + k * h / 5), w, h / 5, fc='white' if k % 2 else '#f8f5ee', ec='none', zorder=2))
    ax.add_patch(Rectangle((x, y), w, h, fc='none', ec='#cfc9ba', lw=.45, zorder=6))
    for t, k, d in ev: ax.add_patch(FancyBboxPatch((x + t * w / 100 + .5, y + k * h / 5 + h / 5 * .22), max(d * w / 100 - 1, .6), h / 5 * .56, boxstyle='round,pad=.3,rounding_size=.7', fc=c, ec='none', zorder=5))


# ================================================================= 1  virtual couple
box(4, 4, 150, Y - 8, '#a59468', .94, .7, 5); head(14, 1, 'Virtual couple', '#86733f'); x0, w0 = 38, 104
txt(5.8, 239, 'day A', T2, INDIGO, ha='left', w='semibold'); txt(5.8, 207, 'day B', T2, dark(OCHRE, .2), ha='left', w='semibold'); strip(x0, 226.5, w0, 25, S1, INDIGO); strip(x0 + 8, 194.5, w0, 25, S2, OCHRE)
BY = 107
box(9, BY, 140, 36, SLATE, .9, .6, 3, 3); px = np.array([0, 4, 4, 13, 13, 15, 15, 33, 33, 40, 40, 47, 47, 56]) + 14; pv = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]); ax.plot(px, BY + 22 + pv * 9, color=SLATE, lw=.9, zorder=6)
qx = np.array([0, 4, 4, 11, 11, 22, 22, 29, 29, 40, 40, 47, 47, 56]) + 14; ax.plot(qx, BY + 5 + pv * 9, color=CARMINE, lw=1.1, zorder=6)
for a in (11, 29): ax.add_patch(Rectangle((14 + a, BY + 5), 11, 8.6, fc=tint(CARMINE, .88), ec=tint(CARMINE, .4), zorder=5, hatch='////', lw=0))
txt(74.5, BY + 27.8, 'replay with the', ha='left'); txt(74.5, BY + 18.2, "target home's", ha='left'); txt(74.5, BY + 8.6, 'detector timing', c=CARMINE, ha='left')
def gate(x, y, s, c): p = Path([(x, y - s), (x + s * .9, y - s), (x + s * 1.7, y - s * .5), (x + s * 2.1, y), (x + s * 1.7, y + s * .5), (x + s * .9, y + s), (x, y + s), (x + s * .55, y), (x, y - s)], [1, 3, 3, 2, 3, 3, 2, 3, 3]); ax.add_patch(PathPatch(p, fc=tint(c, .55), ec=dark(c, .15), lw=.8, zorder=9))
gx = 60
for k in range(5):
    y = 154.5 + k * 7.7; gate(gx, y, 3.4, RC[k]); a, b = 38.9 + k * 1.45, 48.6 + k * 1.75
    route([(a, 226.3), (a, y + 1.5), (gx + 1.4, y + 1.5)], INDIGO, .7, 7, 2, tip=False); route([(b, 194.3), (b, y - 1.5), (gx + 1.4, y - 1.5)], OCHRE, .7, 7, 2, tip=False); route([(gx + 7.2, y), (72.5 + k * 3.1, y), (72.5 + k * 3.1, BY + 36.6)], dark(RC[k], .1), 1., 7, 2.5, ms=4); arrow((72.5 + k * 3.1, BY - .4), (72.5 + k * 3.1, 101.), dark(RC[k], .1), 1., 7, ms=4)
txt(92.5, 180.5, 'on whenever', ha='left'); txt(92.5, 170.9, 'anyone is', ha='left'); txt(92.5, 161.3, 'in view', ha='left')
M_ = sorted([(t, k, d, 0) for t, k, d in S1] + [(min(t + 5, 98), k, min(d, 100 - min(t + 5, 98)), 1) for t, k, d in S2]); last = {}; vis = []; hid = []
for t, k, d, w_ in M_:
    if k in last and t <= last[k][1] + 1.2: hid.append((t, k)); last[k][1] = max(last[k][1], t + d); continue
    last[k] = [t, t + d]; vis.append([t, k, last[k], w_])
mw, ly, lh = 110, 60.5, 40; strip(x0, ly, mw, lh, [(t, k, e[1] - t) for t, k, e, _ in vis], '#7c828c'); txt(5.8, 85.5, 'home', ha='left'); txt(5.8, 76, 'log', ha='left')
for t, k in hid[:6]: ax.add_patch(Circle((x0 + t * mw / 100 + 1, ly + (k + .5) * lh / 5), 1.7, fc='white', ec=CARMINE, lw=.7, zorder=8))
ax.add_patch(Circle((41, 53), 1.7, fc='white', ec=CARMINE, lw=.8, zorder=8)); txt(46, 53, 'masked event', ha='left')
lx = np.array([x0 + t * mw / 100 for t, *_ in vis]); le = np.r_[lx[1:], x0 + mw]
for a, b, v in zip(lx, le, vis): ax.add_patch(Rectangle((a, 31), b - a, 13.5, fc=(INDIGO, OCHRE)[v[3]], ec='white', lw=.4, zorder=5))
txt(5.8, 42.5, 'known', ha='left'); txt(5.8, 33, 'source', ha='left'); txt(x0, 21, 'who caused each event', ha='left')
# ================================================================= 2  succession statistic, features of events and of pairs
box(162, 4, 132, Y - 8, CELADON, .92, .7, 5); head(172, 2, 'Succession', dark(CELADON, .25)); N_ = {0: (186, 236), 1: (222, 240), 2: (270, 225), 3: (229, 211), 4: (188, 206)}
for a, b, lw in ((0, 1, 2.1), (1, 3, 1.1), (2, 3, 2.3), (3, 4, 1.4), (0, 3, .9), (1, 2, .5), (0, 4, .5), (2, 4, .4)): ax.add_patch(FancyArrowPatch(N_[a], N_[b], arrowstyle='-|>', mutation_scale=4 + 1.4 * lw, lw=lw, color=tint(SLATE, .3), connectionstyle='arc3,rad=.18', shrinkA=6, shrinkB=6.3, zorder=6))
for k, (a, b) in N_.items(): ax.add_patch(Circle((a, b), 6, fc=tint(RC[k], .45), ec=dark(RC[k], .1), lw=.8, zorder=8))
for k, s_, dx, dy, ha in ((0, 'bed', 0, 11, 'center'), (1, 'bath', 9, 4.5, 'left'), (2, 'kitchen', 2, 11.5, 'center'), (3, 'living', 9.5, -4, 'left'), (4, 'door', 0, -11.5, 'center')): txt(N_[k][0] + dx, N_[k][1] + dy, s_, ha=ha)
cx, cy, cw = 174, 150, 108; bw = cw / 12
for i, v in enumerate((.25, .9, 1.6, 1.25, .8, .5, .3, .2, .14, .1, .1, .08)): ax.add_patch(Rectangle((cx + i * bw + .7, cy), bw - 1.4, v * 19, fc=CELADON if v > .32 else '#ccd1cd', ec='none', zorder=5))
ax.plot([cx, cx + cw], [cy + 5.6] * 2, color=CARMINE, lw=.9, ls=(0, (3, 2)), zorder=7); ax.plot([cx, cx + cw], [cy, cy], color=INK, lw=.7, zorder=7); txt(cx + cw - 7, cy + 12, 'chance', c=CARMINE, ha='right'); txt(cx + cw - 3, cy + 27, 'bath after bed', ha='right'); txt(cx + cw / 2, cy - 7, 'seconds since the bed'); arrow((206, 200), (200, 183), SLATE, .9, ms=5); txt(228, 133, 'counted without a label', c=dark(CELADON, .4), style='italic')
ty = 75; tc = [None, BLUE, SEQ, DIV]
for i in range(11):
    for j in range(4): v = g.random(); ax.add_patch(Rectangle((193 + i * 8.8, ty + (3 - j) * 9.2), 7.7, 8, fc=tint(RC[vis[i][1]], .12) if j == 0 else tc[j](.12 + .55 * v), ec='white', lw=.3, zorder=5))
for j, s_ in enumerate(('room', 'gap', 'on', 'hour')): txt(190.8, ty + (3 - j) * 9.2 + 4, s_, ha='right')
txt(228, ty + 44, 'event features', T2, w='semibold'); txt(228, 63, 'pair features', T2, w='semibold')
for j, (s_, c) in enumerate((('elapsed', SLATE), ('still on', INDIGO), ('same room', OCHRE), ('succession', CELADON))): a = 168 + (j % 2) * 61; b = 42.5 - (j // 2) * 15.5; box(a, b, 59, 13.4, c, .86, .7, 3, 5); txt(a + 29.5, b + 6.6, s_)
txt(228, 18, 'of each pair of events')
# ================================================================= 3  encoder
box(302, 51, 108, Y - 55, INDIGO, .94, .7, 5); head(312, 3, 'Encoder', INDIGO); n = 8; ex = np.linspace(316, 396, n); R = [76, 95, 129, 176, 195, 215]
for y, d in ((R[0], 1), (R[1], 0), (R[3], 1), (R[4], 0)):
    for i in range(n - 1): p, q = (ex[i] + 3.4, y), (ex[i + 1] - 3.4, y); arrow(*((p, q) if d else (q, p)), INDIGO, .7, ms=4)
for i in range(n):
    for a, b in ((R[0], R[1]), (R[3], R[4]), (R[4], R[5])): ax.plot([ex[i]] * 2, [a + 3.4, b - 3.4], color=tint(INDIGO, .4), lw=.7, zorder=4)
    for j in range(n): v = np.exp(-abs(i - j) / 2.2) * g.random(); ax.plot([ex[i], ex[j]], [R[1] + 3.4, R[2] - 3.4], color=(INDIGO, OCHRE)[(i + j) % 2], lw=.3 + 1.6 * v, alpha=.2 + .55 * v, zorder=3); v = np.exp(-abs(i - j) / 1.5) * g.random(); ax.plot([ex[i], ex[j]], [R[2] + 3.4, R[3] - 3.4], color=PLUM, lw=.25 + 1.3 * v, alpha=.12 + .55 * v, zorder=3)
for k, y in enumerate(R):
    for i in range(n): ax.add_patch(Circle((ex[i], y), 3.4, fc=tint(PLUM, .6) if k == 2 else tint((INDIGO, OCHRE)[vis[i][3]], .5) if k == 5 else 'white', ec=PLUM if k == 2 else INDIGO, lw=.9, zorder=8))
for y, s_, c in ((85.5, 'both directions', INDIGO), (157.5, 'attention with', PLUM), (148, 'pair features', PLUM), (185.5, 'both directions', INDIGO), (205, 'event in context', INDIGO)): w_ = len(s_) * 5.1 + 4; ax.add_patch(Rectangle((356 - w_ / 2, y - 4.6), w_, 9.2, fc=tint(INDIGO, .94), ec='none', zorder=9, alpha=.94)); txt(356, y, s_, c=dark(c, .15))
# ================================================================= 4  link scores
box(418, 129, 118, Y - 133, OCHRE, .93, .7, 5); head(428, 4, 'Link scores', dark(OCHRE, .15)); m, q = 16, 5.4; lx0, ly0 = 428, 156; yy = np.array([v[3] for v in vis][:m]); G = np.zeros((m, m)); l = {}
for j in range(m):
    if yy[j] in l: G[l[yy[j]], j] = 1
    l[yy[j]] = j
R_ = np.clip(.75 * np.exp(-(np.arange(m)[None] - np.arange(m)[:, None] - 1) / 2.8) * g.random((m, m)) + .55 * G, 0, 1)
for i in range(m):
    for j in range(i, m): ax.add_patch(Rectangle((lx0 + j * q, ly0 + (m - 1 - i) * q), q - .4, q - .4, fc=SEQ(R_[i, j] * .9) if j > i else tint((INDIGO, OCHRE)[yy[i]], .15), ec='none', zorder=5))
    ax.add_patch(Rectangle((lx0 + m * q + 3, ly0 + (m - 1 - i) * q), 5, q - .4, fc=BLUE(.1 + .6 * g.random() ** 2), ec='none', zorder=5)); ax.add_patch(Rectangle((lx0 + i * q, ly0 - 8.2), q - .4, 5, fc=BLUE(.1 + .6 * g.random() ** 2), ec='none', zorder=5))
txt(lx0 + 22, ly0 + 38, '$s(i \\to j)$', 8.4); txt(lx0 + 20, ly0 + 23, 'is $j$ next'); txt(lx0 + 20, ly0 + 13.5, 'after $i$?'); txt(lx0 + m * q + 14, ly0 + m * q / 2, 'last event', rotation=270); txt(lx0 + m * q / 2, ly0 - 15.5, 'first event')
# ================================================================= 5  exact layer
box(418, 4, 118, 117, CARMINE, .95, .8, 5); head(428, 5, 'Exact layer', CARMINE, 110); N = 8; ax0, ay0, sx, sy = 441, 34, 12.2, 8.9; pth = [(0, 0), (1, 0), (2, 2), (3, 2), (4, 4), (5, 5), (6, 5), (7, 7)]
for t in range(N - 1):
    for k in range(t + 1): ax.plot([ax0 + t * sx, ax0 + (t + 1) * sx], [ay0 + k * sy] * 2, color='#cdbcbd', lw=.55, zorder=3); ax.plot([ax0 + t * sx, ax0 + (t + 1) * sx], [ay0 + k * sy, ay0 + (t + 1) * sy], color='#ded2d2', lw=.5, zorder=3)
for a, b in zip(pth[:-1], pth[1:]): ax.plot([ax0 + a[0] * sx, ax0 + b[0] * sx], [ay0 + a[1] * sy, ay0 + b[1] * sy], color=CARMINE, lw=1.8, zorder=6, solid_capstyle='round')
for t in range(N):
    for k in range(t + 1): on = (t, k) in pth; v = g.random(); ax.add_patch(Circle((ax0 + t * sx, ay0 + k * sy), 3 if on else 1.3 + 1.2 * v, fc=CARMINE if on else tint(CARMINE, .75 - .3 * v), ec='white', lw=.4, zorder=8))
txt(ax0 - 2, 95.5, 'stay, or switch', ha='left'); txt(ax0 - 2, 86, 'back to', ha='left'); txt(ax0 - 2, 76.5, 'the other', ha='left'); txt(ax0 + 3.5 * sx, 24, 'newest event'); txt(ax0 - 13, 61, "other's last event", rotation=90); txt(477, 12.5, 'sum over all splits', T2, CARMINE, w='semibold')
# ================================================================= 6  one split
box(544, 4, X - 548, Y - 8, PLUM, .94, .7, 5); head(554, 6, 'One split', PLUM); ux, uw = 553, 150; seq = np.array([v[3] for v in vis]); nn = len(seq); wv = uw / nn; dy = [240 - k * 8.7 for k in range(5)]
for r_ in range(5):
    s_ = seq.copy()
    for _ in range(r_ and g.integers(1, 3)): a = g.integers(2, nn - 3); b = min(nn, a + g.integers(1, 5)); s_[a:b] = 1 - s_[a:b]
    for i in range(nn): ax.add_patch(Rectangle((ux + i * wv, dy[r_]), wv - .3, 6.9, fc=tint((INDIGO, OCHRE)[s_[i]], .12), ec='none', zorder=5))
um = ux + uw / 2; txt(um, 197, 'splits drawn at random'); arrow((um, 191), (um, 183.5), PLUM, 1.2, ms=6); box(ux + 10, 167, uw - 20, 16, PLUM, .84, .8, 4, 5); txt(um, 175, 'least expected error', T2, dark(PLUM, .2), w='semibold'); arrow((um, 167), (um, 159.5), PLUM, 1.2, ms=6); ph = 32
for v_, y0_, c in ((0, 126, INDIGO), (1, 89, OCHRE)): e = [(t, k, u[1] - t) for t, k, u, w_ in vis if w_ == v_]; strip(ux, y0_, uw, ph, e, c); ax.plot([ux + t * uw / 100 + 1 for t, *_ in e], [y0_ + (k + .5) * ph / 5 for _, k, _ in e], color=c, lw=.7, alpha=.55, zorder=4)
z_ = np.linspace(0, 100, 160); cert = np.clip(.95 - .5 * np.exp(-((z_ - 34) / 5) ** 2) - .35 * np.exp(-((z_ - 71) / 7) ** 2) + .02 * g.standard_normal(160), 0, 1); xs = np.linspace(ux, ux + uw, 160); ax.fill_between(xs, 58, 58 + 24 * cert, color=tint(PLUM, .72), zorder=4, lw=0); ax.plot(xs, 58 + 24 * cert, color=PLUM, lw=.9, zorder=5); ax.plot([ux, ux + uw], [58, 58], color=INK, lw=.6, zorder=6); txt(um, 50.5, 'certainty of each event')
for i, (s_, c) in enumerate((('moves', INDIGO), ('visits', OCHRE), ('together', CELADON))): box(ux - 1 + i * 51, 25.5, 49.5, 15.5, c, .86, .8, 4, 5); txt(ux + 23.7 + i * 51, 33.2, s_)
txt(um, 16, 'counted without identity')
# ================================================================= links between the stages
for k in range(5): curve_((x0 + mw, ly + (k + .5) * lh / 5), (cx - 2.5, cy + 3 + k * 4), dark(RC[k], .1), .9, .8, 11, .5, tip=True)
for j in range(4): curve_((x0 + mw, ly + 4 + j * 10), (165.3, ty + (3 - j) * 9.2 + 4), SLATE, .9, .7, 11, .6, tip=True)
for i in range(n): c_ = (INDIGO, OCHRE)[vis[i][3]]; ya = ty + 34 - i * 4.55; route([(289.5, ya), (306.5 - i * 1.55, ya), (306.5 - i * 1.55, 69.3 - i * 1.85), (ex[i], 69.3 - i * 1.85), (ex[i], R[0] - 3)], c_, .85, 9, 2, tip=False); ax.add_patch(Circle((289.5, ya), 1.1, fc='white', ec=c_, lw=.8, zorder=13))
for i in range(6): curve_((cx + cw + 1, cy + 2 + i * 3.6), (307, R[2] + 24.5 + (i - 2.5) * .9), CELADON, .85, .8, 11, .55); curve_((290.5, 27.5 + i * 5), (307, R[2] + (i - 2.5) * .9), (SLATE, INDIGO, OCHRE, CELADON, RC[2], PLUM)[i], .85, .8, 11, .55)
arrow((306, R[2] + 24.5), (316, R[2] + 24.5), CELADON, 1.3, ms=6); arrow((306, R[2]), (312.8, R[2]), OCHRE, 1.3, ms=6)
for i in range(n): yb = 250 - i * 3.35; c_ = (INDIGO, OCHRE)[vis[i][3]]; route([(ex[i], R[5] + 3.4), (ex[i], yb), (423, yb)], c_, .85, 9, 3, tip=False); ax.add_patch(Circle((423.5, yb), 1.3, fc=c_, ec='white', lw=.35, zorder=13))
arrow((477, 129), (477, 120.8), OCHRE, 1.8, ms=8)
for r_ in range(5): curve_((ax0 + 7 * sx + 3.4, ay0 + (7 - r_ * 1.4) * sy), (551, dy[r_] + 3.4), CARMINE, .95, .75, 11, .5, tip=True)
box(302, 12, 108, 33, CARMINE, .9, .9, 4, 13); txt(356, 37.5, 'training: make the', c=dark(CARMINE, .15)); txt(356, 28.3, 'true split probable', c=dark(CARMINE, .15)); txt(356, 19.1, 'no identities needed', c=CARMINE, style='italic')
route([(x0 + mw, 37.7), (158, 37.7), (158, 8.2), (297, 8.2), (297, 22), (302.5, 22)], INDIGO, 1.6, r=4, ms=6); route([(x0 + mw, 37.7), (158, 37.7), (158, 8.2), (297, 8.2), (297, 20)], OCHRE, .8, r=4, ls=(0, (4, 3)), tip=False)
arrow((418, 22), (409.8, 22), CARMINE, 1.5, ms=7); route([(356, 45), (356, 52.5)], CARMINE, 1.3, ls=(0, (3, 1.6)), ms=6); route([(410, 38), (414.2, 38), (414.2, 172), (426.5, 172)], CARMINE, 1.2, r=4, ls=(0, (3, 1.6)), ms=6)
fig = f.save('fig1')
