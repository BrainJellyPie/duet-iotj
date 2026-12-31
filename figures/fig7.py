"""Figure 7: a whole day, how long identities last, and counts that do not need them."""
from figlib import *
D = data(7); f = Sheet(2.64); yt = f.h - .118
d = D['day']; t, y, p, s = arr(d['t']), np.array(d['truth']), np.array(d['duet']), np.array(d['side']); room, cut, order = np.array(d['room']), d['cut'], d['order']; pos = {k: i for i, k in enumerate(order)}; n = len(order); rh = .605; q = np.where(s > 0, p, 1 - p)
for v, (yb_, c, nm) in enumerate(((f.h - .165 - rh, INDIGO, 'Resident A'), (f.h - .195 - 2 * rh, OCHRE, 'Resident B'))):
    ax = f.ax(.45, yb_, 6.69, rh)
    for i in range(n): ax.axhspan(i - .5, i + .5, fc='#f8f5ee' if i % 2 else 'white', ec='none')
    for lab, off, c2, h in ((y, .03, tint(c, .5), .40), (q, -.43, c, .40)):
        k = np.where(lab == v)[0]; b = t[k]; e = np.minimum(np.r_[b[1:], b[-1] + .1], b + .5)
        for a, z, w in zip(b, e, room[k]):
            if w in pos: ax.add_patch(Rectangle((a, pos[w] + off), max(z - a, .014), h, fc=c2, ec='none', zorder=3))
    for k in cut: ax.axvline((t[k] + t[k + 1]) / 2, color=CARMINE, lw=.7, zorder=6, ls=(0, (3, 1.6)))
    ax.set_xlim(d['t0'], d['t1']); ax.set_ylim(-.5, n - .5); ax.set_yticks(range(n)); ax.set_yticklabels([d['rooms'][str(k)] for k in order]); ax.tick_params(axis='y', length=0, pad=2); ax.spines['left'].set_visible(False); T = np.arange(np.ceil(d['t0'] / 2) * 2, d['t1'] + .1, 2); ax.set_xticks(T); ax.set_xticklabels([] if v == 0 else [f'{int(h) % 24} h' for h in T]); ax.tick_params(axis='x', length=0 if v == 0 else 2.2)
    ax.text(.997, .90, nm, transform=ax.transAxes, color=dark(c, .2), fontsize=FS['s'], fontweight='semibold', ha='right', va='center', zorder=9, path_effects=[pe.withStroke(linewidth=2, foreground='white')])
f.title(.02, yt, 'a', 'One day of a virtual couple'); r = f.fig.canvas.get_renderer(); x = 7.14
for t_, kind in (('the two identities are exchanged', 'cut'), ('Duet', 'full'), ('truth', 'pale')):
    k = f.text(x, yt, t_, fontsize=FS['x'], ha='right'); x -= k.get_window_extent(r).width / f.fig.dpi + .04
    if kind == 'cut': f.fig.add_artist(Line2D([(x - .02) / W] * 2, [(yt - .015) / f.h, (yt + .085) / f.h], color=CARMINE, lw=.9, ls=(0, (3, 1.6)))); x -= .16
    else:
        for c in (OCHRE, INDIGO): f.fig.add_artist(Rectangle(((x - .13) / W, (yt + .01) / f.h), .13 / W, .055 / f.h, fc=c if kind == 'full' else tint(c, .5), ec='none', transform=f.fig.transFigure)); x -= .15
        x -= .10
yb = f.h - .195 - 2 * rh - .10 - .155; top = yb - .055; h = top - BM
# ---- b: how long an identity lasts
z = D['span']; x = arr(z['x']); bx = f.ax(.42, BM, 1.66, h)
for m in ('Deep clustering', 'Link classifier', 'Factorial semi-Markov', 'Duet'): k = {'Deep clustering': 'Clustering', 'Factorial semi-Markov': 'Factorial'}.get(m, m); curve(bx, x, arr(z[k]['y']), m, z[k]['band'])
bx.axhline(.5, color=INK, lw=.6); bx.set_xscale('log'); bx.set_xticks([60, 600, 3600, 28800]); bx.set_xticklabels(['1 min', '10 min', '1 h', '8 h']); bx.minorticks_off(); bx.set_ylim(.48, 1.10); bx.set_yticks([.5, .7, .9]); bx.set_ylabel('agreement'); bx.set_xlabel('time between two events'); H, L = bx.get_legend_handles_labels(); bx.legend(H[::-1], L[::-1], loc='upper right', bbox_to_anchor=(1.08, 1.05), handlelength=1.15, handletextpad=.25, labelspacing=.12, ncol=2, columnspacing=.45); f.title(.02, yb, 'b', 'Agreement over time')
# ---- c: counts without names
q = D['left']; mm, Q = q['methods'], np.array(q['Q']); cx = f.ax(3.24, BM - .125, 1.86, top - BM + .125); m_ = .125 / (top - BM + .125)
for i in range(len(mm)):
    for k in range(5): b = Q[i, k] <= Q[:, k].min() + 1e-9; cx.add_patch(Rectangle((k + .03, i + .05), .94, .9, fc=WARM(np.clip(1.15 - Q[i, k] / 85, 0, 1)), ec=INK if b else 'none', lw=.8, zorder=3 if b else 2)); cx.text(k + .5, i + .5, f'{Q[i, k]:.0f}', fontsize=FS['x'], ha='center', va='center', zorder=5)
cx.set_xlim(0, 5); cx.set_ylim(len(mm), 0); cx.set_yticks(np.arange(len(mm)) + .5); cx.set_yticklabels([SHORT.get(m, m) for m in mm]); bold(cx.get_yticklabels()[mm.index('Duet')]); cx.set_xticks(np.arange(5) + .5); cx.set_xticklabels(['moves', 'kitchen', 'bath', 'together', 'pace']); cx.tick_params(length=0, pad=1.2); [s_.set_visible(False) for s_ in cx.spines.values()]; f.title(2.22, yb, 'c', 'Error left (%), 50 homes')
# ---- d: the sixteen real pairs
u, v, w = (np.array(D['real'][k])[:, 0] for k in ('true', 'plain', 'duet')); dx = f.ax(5.62, BM, 1.48, h); dx.plot([0, 140], [0, 140], color=GREY, lw=.8, ls=(0, (3, 2)))
for a, b, c in zip(u, v, w): dx.plot([a, a], [b, c], color='#cfd3d8', lw=.6, zorder=2)
dx.scatter(u, v, s=12, marker='^', fc='#9aa1ab', ec='white', lw=.3, label='read as one resident', zorder=3); dx.scatter(u, w, s=13, fc=CARMINE, ec='white', lw=.3, label='Duet', zorder=4); lo, hi = min(u.min(), w.min()) - 2, max(v.max(), u.max()); dx.set_xlim(lo, u.max() + 2); dx.set_ylim(lo, hi * 1.30); dx.set_xlabel('true number of moves'); dx.set_ylabel('counted'); dx.legend(loc='upper left', bbox_to_anchor=(.01, 1.03), handlelength=.7, labelspacing=.1); f.title(5.24, yb, 'd', 'Moves of the real pairs')
fig = f.save('fig7')
