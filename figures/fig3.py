"""Figure 3: fifty unseen homes, all methods, home by home, by certainty and by the difficulty of a window."""
from figlib import *
from scipy.stats import gaussian_kde
D = data(3); names = D['names']; n = len(names); best = D['best']; f = Sheet(2.54); yt = f.h - .118
NET = ('Graph Transformer', 'Behavior cloning', 'Link classifier', 'Deep clustering', 'Conv-TasNet', 'TF-GridNet', 'DPRNN'); FAM = {'Duet': ('D', CARMINE), 'One resident': ('o', GREY)}
# ---- a: homes, means and the three further scores
y0, h = BM, f.h - .30 - BM; ax = f.ax(1.25, y0, 1.80, h); ax.set_ylim(n - .45, -.55); ax.set_xlim(-.06, .72)
for i, m in enumerate(names):
    x = np.array(D['homes'][m])[:, 0]; c, k, _ = METHOD[m]; b = m == 'Duet'; ax.axhspan(i - .5, i + .5, fc=tint(CARMINE, .92) if b else '#f8f6f0' if i % 2 else 'white', ec='none', zorder=0)
    if x.std() > 1e-6: g = np.linspace(-.05, .72, 200); d = gaussian_kde(x, .35)(g); ax.fill_between(g, i - .02, i - .02 - .46 * d / d.max(), fc=tint(c, .5), ec=c, lw=.5, zorder=2); ax.scatter(x, i + np.array(D['jitter'][m]), s=3, fc=c, ec='none', alpha=.6, zorder=3)
    ax.plot(D['ci'][m], [i, i], color=INK, lw=1.3, zorder=5, solid_capstyle='butt'); ax.scatter([x.mean()], [i], s=17 if b else 13, marker='D', fc=c, ec='white', lw=.6, zorder=6)
    q, w = FAM.get(m, ('s', PLUM) if m in NET else ('^', '#2f6489')); ax.plot([-1.17 / 1.80], [i], transform=ax.get_yaxis_transform(), marker=q, ms=3.6 if q != '^' else 4.2, color=w, mec='none', clip_on=False)
ax.set_yticks(range(n)); ax.set_yticklabels([SHORT.get(m, m) for m in names]); ax.tick_params(axis='y', length=0, pad=2.5); bold(ax.get_yticklabels()[0]); ax.spines['left'].set_visible(False); ax.set_xlabel('adjusted Rand index (ARI) of a home'); grid(ax, 'x')
hx = f.ax(3.09, y0, .80, h); hx.set_ylim(n - .45, -.55); hx.set_xlim(0, 3); hx.axis('off')
for j, (k, lab, a, b_) in enumerate(((1, 'Acc.', .55, .85), (2, 'Bal.', .45, .85), (3, 'Link', .78, .95))):
    for i, m in enumerate(names): v = np.array(D['homes'][m])[:, k].mean(); hx.add_patch(Rectangle((j + .04, i - .45), .92, .90, fc=COOL(np.clip((v - a) / (b_ - a), 0, 1)), ec='none')); hx.text(j + .5, i, f'{v:.2f}', fontsize=FS['x'], ha='center', va='center')
    f.text(3.09 + .80 / 3 * (j + .5), y0 + h + .025, lab, fontsize=FS['x'], ha='center')
f.title(.02, yt, 'a', 'Fifty homes never seen in training')
for x, m, c, s in ((.08, 's', PLUM, 'network'), (.62, '^', '#2f6489', 'tracker')): f.fig.add_artist(Line2D([x / W], [(y0 + h + .059) / f.h], marker=m, ms=3.6 if m == 's' else 4.2, color=c, mec='none', ls='none')); f.text(x + .06, y0 + h + .025, s, fontsize=FS['x'])
# ---- b: home by home
yb = .985; b0 = yb + .10 + .285; bh = f.h - .175 - b0; bx = f.ax(4.40, b0, 1.06, bh); u, v = np.array(D['homes'][best])[:, 0], np.array(D['homes']['Duet'])[:, 0]; k = np.array(D['sensors']); norm = Normalize(0, k.max() * 1.05)
bx.plot([0, .7], [0, .7], color=GREY, lw=.8, ls=(0, (3, 2))); bx.fill_between([0, .7], [0, .7], .7, color=tint(CARMINE, .94), lw=0); bx.scatter(u, v, c=k, cmap=SEQ, norm=norm, s=13, ec='#8a7f73', lw=.3, zorder=4); bx.set_xlim(0, .62); bx.set_ylim(0, .7); bx.set_xticks([0, .2, .4, .6]); bx.set_yticks([0, .2, .4, .6]); bx.set_xlabel('ARI, ' + SHORT.get(best, best).lower()); bx.set_ylabel('ARI, Duet'); bx.text(.99, .04, f'{(v > u).sum()} of {len(u)} homes', transform=bx.transAxes, ha='right', fontsize=FS['x'], color=CARMINE)
ix = bx.inset_axes([.10, .845, .17, .05]); ix.imshow(np.linspace(k.min(), k.max(), 100)[None], cmap=SEQ, norm=norm, aspect='auto'); ix.set_xticks([]); ix.set_yticks([]); [q.set(visible=True, linewidth=.4) for q in ix.spines.values()]
for x, t, ha in ((.085, str(k.min()), 'right'), (.285, str(k.max()), 'left')): bx.text(x, .87, t, transform=bx.transAxes, fontsize=FS['x'], ha=ha, va='center')
bx.text(.02, .975, 'sensors', transform=bx.transAxes, fontsize=FS['x'], va='center')
f.title(4.02, yt, 'b', 'Home by home')
# ---- c: most certain windows first
e = D['cert']; x, y = arr(e['x']), arr(e['duet']); cx = f.ax(6.00, b0, 1.03, bh); cx.fill_between(x, e['all'], y, color=CARMINE, alpha=.12, lw=0); cx.plot(x, arr(e['best']), color=GREY, lw=1, ls=(0, (3, 2))); cx.plot(x, y, color=CARMINE, lw=1.7); cx.axhline(e['all'], color=INK, lw=.65); cx.set_ylim(.2, 1.04); cx.set_xlim(0, 101); cx.set_xticks([0, 50, 100]); cx.set_yticks([.2, .4, .6, .8, 1]); cx.set_xlabel('most certain (%)'); cx.set_ylabel('ARI')
cx.text(100, .955, 'best order', ha='right', va='center', fontsize=FS['x'], color='#5f656f'); cx.text(100, e['all'] - .085, 'all windows', ha='right', va='center', fontsize=FS['x']); cx.text(4, .485, 'by certainty', fontsize=FS['x'], color=CARMINE, va='center'); f.title(5.62, yt, 'c', 'Certain windows')
# ---- d, e: what makes a window hard
SH = ['Duet', best, 'Deep clustering']; ch = yb - .055 - y0; A = []
for x, w, key, lab in ((4.40, 1.12, 'switch', 'resident changes (%)'), (5.86, 1.26, 'hidden', 'masking events (%)')):
    a = f.ax(x, y0, w, ch); z = D[key]
    for m in SH: r = z[m]; curve(a, arr(r['x']), arr(r['y']), m, r['band'])
    a.set_ylim(0, .80); a.set_yticks([0, .2, .4, .6]); a.spines['left'].set_bounds(0, .66); a.set_xlabel(lab); grid(a); A.append(a)
A[0].set_ylabel('ARI'); A[1].set_yticklabels([]); H, L = A[0].get_legend_handles_labels(); f.fig.legend(H, L, ncol=3, loc='center', bbox_to_anchor=((4.40 + 7.12) / 2 / W, (yb - .115) / f.h), columnspacing=1.6, handlelength=1.8)
f.title(4.02, yb, 'd', 'Interleaving'); f.title(5.62, yb, 'e', 'Masking')
fig = f.save('fig3')
