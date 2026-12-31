"""Figure 4: the exact layer. Training crossed with decoding, distance to the true model, calibration, and the worth of each part."""
from figlib import *
D = data(4); f = Sheet(1.66); yt = f.h - .118; h = f.h - .175 - BM; r = np.random.default_rng(0)
# ---- a: two ways to train, four ways to decide
z, q = D['cross'], D['cross_ci']; ax = f.ax(1.02, BM, 1.16, h); KEY = (('risk', 'least expected\nerror'), ('vote', 'majority'), ('best', 'most probable'), ('greedy', 'one event after\nthe other'))
for i, (k, l) in enumerate(KEY):
    for t, dy, c, mk in (('exact', -.19, CARMINE, 'D'), ('link', .19, INDIGO, 'o')):
        v = np.array(z[t][k]); y = i + dy; ax.barh(y, v.mean(), height=.35, fc=tint(c, .70), ec=c, lw=.6, zorder=2); ax.scatter(v, y + r.uniform(-.13, .13, len(v)), s=2.2, fc=c, ec='none', alpha=.5, zorder=3); ax.plot(q[t][k], [y, y], color=INK, lw=1.2, zorder=4, solid_capstyle='butt')
ax.set_ylim(3.5, -.5); ax.set_xlim(0, .72); ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in KEY]); ax.get_yticklabels()[0].set_color(CARMINE); ax.tick_params(axis='y', length=0, pad=2); ax.set_xticks([0, .2, .4, .6]); ax.set_xlabel('ARI of a home'); grid(ax, 'x')
for y, t, c in ((.415, 'exact layer', CARMINE), (.275, 'link by link', INDIGO)): ax.text(1.0, y - .22, t, transform=ax.transAxes, ha='right', fontsize=FS['x'], color=c)
f.title(.02, yt, 'a', 'Training and decision')
# ---- b: against the true model
s = D['sim']; o = sorted(range(len(s['ari'])), key=lambda k: -s['ari'][k]); s = {k: [s[k][j] for j in o] for k in ('methods', 'ari', 'ci')}; nm = s['methods']; bx = f.ax(3.32, BM, .92, h); bx.axvspan(D['sim_limit'], 1, fc='#f4f2ec', ec='none'); bx.axvline(D['sim_limit'], color=INK, lw=.8, ls=(0, (3, 2)))
for i, (k, v, c_) in enumerate(zip(nm, s['ari'], s['ci'])): col = INK if k == 'Bayes risk' else METHOD[k][0]; bx.barh(i, v, height=.72, fc=tint(col, .74), ec=col, lw=.7); bx.plot(c_, [i, i], color=INK, lw=1.2, solid_capstyle='butt'); bx.text(.012, i, f'{v:.2f}', ha='left', va='center', fontsize=FS['x'])
bx.set_yticks(range(len(nm))); bx.set_yticklabels(['True model' if k == 'Bayes risk' else SHORT.get(k, k) for k in nm]); bold(bx.get_yticklabels()[1]); bx.tick_params(axis='y', length=0, pad=2); bx.set_ylim(len(nm) - .5, -.6); bx.set_xlim(0, .42); bx.set_xticks([0, .2, .4]); bx.set_xlabel('ARI, simulated homes'); f.title(2.30, yt, 'b', 'Distance to the true model')
# ---- c: calibration
k = D['calib']; dx = f.ax(4.66, BM, .98, h); h_ = arr(k['hist']); dx.plot([0, 1], [0, 1], color=GREY, lw=.8, ls=(0, (3, 2))); dx.bar(np.arange(20) / 20 + .025, h_, width=.046, fc='#ece2cb', ec='white', lw=.3, zorder=1)
for (x, y), (c, l, m, ls) in zip(k['lines'], ((CELADON, 'under 1 min', '^', '-'), (OCHRE, '1–10 min', 's', '-'), (INDIGO, 'over 10 min', 'o', '-'))): dx.plot(x, y, color=c, lw=1.1, ls=ls, marker=m, ms=2.7 * MSIZE[m], mec='white', mew=.3, label=l, zorder=4)
dx.set_xlim(0, 1.01); dx.set_ylim(0, 1.47); dx.set_xticks([0, .5, 1]); dx.set_yticks([0, .5, 1]); dx.set_xlabel('stated probability'); dx.set_ylabel('observed share'); dx.legend(loc='upper left', bbox_to_anchor=(.0, 1.015), labelspacing=.06, handlelength=1.4); dx.spines['left'].set_bounds(0, 1); f.title(4.32, yt, 'c', 'Calibration')
# ---- d: parts
p = D['parts']; gx = f.ax(6.43, BM, .70, h); LAB = p['labels']
for i, (d, m, c_) in enumerate(zip(p['dots'], p['mean'], p['ci'])): c = CARMINE if i == 0 else INDIGO; d = np.array(d); gx.scatter(d[:, 0], d[:, 1], s=4, fc=c, alpha=.45, ec='none'); gx.plot(c_, [i, i], color=INK, lw=1.3, zorder=4, solid_capstyle='butt'); gx.scatter([m], [i], marker='D', s=13, fc=c, ec='white', lw=.6, zorder=5)
gx.axvline(0, color=INK, lw=.7); gx.set_xlim(-.24, .10); gx.set_xticks([-.2, 0]); gx.set_xticklabels(['−0.2', '0.0']); gx.set_yticks(range(len(LAB))); gx.set_yticklabels([{'no statistic': 'no succession\nstatistic'}.get(l, l) for l in LAB]); gx.tick_params(axis='y', length=0, pad=2); gx.set_ylim(len(LAB) - .5, -.6); gx.set_xlabel('change of ARI'); grid(gx, 'x'); gx.spines['left'].set_visible(False); f.title(5.74, yt, 'd', 'Without one part')
fig = f.save('fig4')
