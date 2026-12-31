"""Figure 5: real people. Twelve households, sixteen sessions of pairs, certainty, and the training data."""
from figlib import *
D = data(5); f = Sheet(3.02); yt = f.h - .118; yb = 1.345; r0 = yb + .10 + .285; rh = f.h - .175 - r0
SH = ('Duet', 'Factorial semi-Markov', 'sMRT tracker', 'Hypothesis tracking', 'Link classifier')
# ---- a: how long a detector stays silent
ax = f.ax(.20, r0, 1.22, rh)
for k, c, l, ls, lw in (('solo', SLATE, 'training homes', '-', 1.1), ('couple', OCHRE, 'household 1', '-', 1.1), ('replay', CARMINE, 'after replay', (0, (3.5, 1.4)), 1.6)):
    x, y = map(arr, D['timing'][k]); ax.plot(x, y, color=c, lw=lw, ls=ls, label=l); None if k == 'replay' else ax.fill_between(x, y, color=c, alpha=.20, lw=0)
ax.set_xscale('log'); ax.set_xlim(2.5, 9000); ax.set_ylim(0, ax.get_ylim()[1] * 1.60); ax.set_yticks([]); ax.set_xticks([10, 60, 600, 3600]); ax.set_xticklabels(['10 s', '1 min', '10 min', '1 h']); ax.minorticks_off(); ax.legend(loc='upper right', bbox_to_anchor=(1.04, 1.01), handlelength=1.3, labelspacing=.10); ax.set_xlabel('time to the next onset'); ax.set_ylabel('share of intervals', labelpad=1); f.title(.02, yt, 'a', 'Detector timing')
# ---- b: every household
z = D['house']; V = {m: np.array(z['value'][m]) for m in z['value']}; n = len(z['order']); bx = f.ax(1.92, r0, 2.60, rh); xs = np.arange(n)
for i in range(n): bx.axvspan(i - .5, i + .5, fc='#f8f5ee' if i % 2 == 0 else 'white', ec='none', zorder=0)
for j, m in enumerate(SH): c, k, _ = METHOD[m]; w = m == 'Duet'; bx.scatter(xs + (j - 2) * .15, V[m][:, 0], s=(27 if w else 16) * MSIZE[k] ** 2, marker=k, fc=c, ec='white', lw=.45, zorder=6 if w else 4, label=SHORT.get(m, m))
bx.axhline(.5, color=INK, lw=.7); bx.set_xlim(-.5, n - .5); bx.set_ylim(.345, .92); bx.set_yticks([.5, .6, .7, .8, .9])
for m, x_, y_ in (('Duet', -.12, .437), ('Factorial semi-Markov', 4.9, .437), ('sMRT tracker', 9.4, .437), ('Hypothesis tracking', -.12, .380), ('Link classifier', 4.9, .380)): c, k, _ = METHOD[m]; bx.scatter([x_], [y_], s=(27 if m == 'Duet' else 16) * MSIZE[k] ** 2, marker=k, fc=c, ec='white', lw=.45, zorder=6); bx.text(x_ + .32, y_, SHORT.get(m, m), fontsize=FS['x'], ha='left', va='center')
bx.set_xlim(-.5, n - .5); bx.set_xticks(xs); bx.set_xticklabels([str(o) for o in z['order']]); bx.tick_params(axis='x', length=0); bx.set_xlabel('household'); bx.set_ylabel('agreement', labelpad=1); grid(bx); f.title(1.58, yt, 'b', 'Twelve households, less than 1 min apart')
# ---- c: mean of the households
q = D['mean']; nm = q['methods']; cx = f.ax(5.78, BM + .02, 1.33, f.h - .175 - BM - .02)
for i, m in enumerate(nm):
    c, k, _ = METHOD[m]; w = m == 'Duet'
    for t, dy, a in ((0, -.17, 1.), (1, .17, .45)): lo, hi = q['ci'][m][t]; cx.plot([lo, hi], [i + dy] * 2, color=c, lw=1.1, alpha=a if a == 1 else .6, zorder=3, solid_capstyle='butt'); cx.scatter([q['mean'][m][t]], [i + dy], s=(24 if w else 15) * MSIZE[k] ** 2, marker=k, fc=c if t == 0 else 'white', ec='white' if t == 0 else c, lw=.45 if t == 0 else .9, zorder=5)
cx.axvline(.5, color=INK, lw=.7); cx.set_ylim(len(nm) - .4, -.6); cx.set_yticks(range(len(nm))); cx.set_yticklabels([SHORT.get(m, m) for m in nm]); bold(cx.get_yticklabels()[nm.index('Duet')]); cx.tick_params(axis='y', length=0, pad=2); cx.set_xlim(.46, .79); cx.set_xticks([.5, .6, .7]); cx.set_xlabel('agreement'); grid(cx, 'x'); cx.spines['left'].set_visible(False); f.title(4.72, yt, 'c', 'Mean of the households')
# ---- d: sessions of real pairs
s = D['sessions']; nm = s['methods']; top = yb - .055; y0 = BM + .06; dx = f.ax(.42, .76, 1.72, top - .76)
for i, m in enumerate(nm):
    v = np.array(s['score'][m]); c, k, _ = METHOD[m]; dx.bar(i, v.mean(), width=.78, fc=tint(c, .68), ec=c, lw=.7); dx.scatter(i + np.array(s['jitter'][m]), v, s=3.4 * MSIZE[k] ** 2, marker=k, fc=c, ec='white', lw=.2, zorder=4, alpha=.9); dx.plot([i, i], s['ci'][m], color=INK, lw=1.2, zorder=5)
dx.set_xticks(range(len(nm))); dx.set_xticklabels([SHORT.get(m, m) for m in nm], rotation=50, ha='right', rotation_mode='anchor'); bold(dx.get_xticklabels()[nm.index('Duet')]); dx.tick_params(axis='x', length=0, pad=-1.2); dx.set_ylim(-.04, .62); dx.set_yticks([0, .2, .4, .6]); dx.set_ylabel('ARI'); dx.set_xlim(-.55, len(nm) - .45); dx.axhline(0, color=INK, lw=.55); dx.spines['bottom'].set_visible(False); grid(dx); f.title(.02, yb, 'd', 'Real pairs, 16 sessions')
# ---- e: certainty of real pairs
z = D['certain']; x = arr(z['x']); hx = f.ax(2.62, y0, .80, top - y0)
for m in ('Factorial semi-Markov', 'Duet'): c, k, ls = METHOD[m]; w = m == 'Duet'; hx.plot(x, arr(z[m]), color=c, lw=1.7 if w else 1.1, ls=ls, marker=k, ms=(3.4 if w else 3) * MSIZE[k], mec='white', mew=.35, markevery=(1, 3), zorder=5 if w else 3)
hx.text(30, .775, 'Duet', color=METHOD['Duet'][0], fontsize=FS['x'], fontweight='semibold'); hx.text(3, .312, 'Factorial\nmodel', color=METHOD['Factorial semi-Markov'][0], fontsize=FS['x'], va='bottom', linespacing=1.05); hx.set_xlim(0, 101); hx.set_ylim(.3, 1.0); hx.set_yticks([.4, .6, .8, 1]); hx.set_xticks([0, 50, 100]); hx.set_xlabel('most certain (%)'); hx.set_ylabel('ARI'); grid(hx); f.title(2.30, yb, 'e', 'Certainty')
# ---- f: what carries over to another home
w = D['variety']; gx = f.ax(3.86, y0 + .10, .84, top - y0 - .10); lab = w['names']
for i, (v, c_) in enumerate(zip(w['mean'], w['ci'])): c = SLATE if i == 0 else CARMINE; gx.bar(i, v, width=.76, fc=tint(c, .62), ec=c, lw=.7, hatch='/////' if i == 0 else None); gx.plot([i, i], c_, color=INK, lw=1.2, zorder=5)
gx.set_xticks(range(len(lab))); gx.set_xticklabels(['', ''] + lab[2:]); gx.text(.5, -.043, 'apt.', fontsize=FS['x'], ha='center', va='center'); gx.set_xlabel('homes in training', labelpad=1); gx.set_ylim(0, .56)
for x_, t, c in ((0, 'labels', SLATE), (1, 'virtual', CARMINE)): gx.text(x_, .20, t, rotation=90, ha='center', va='bottom', fontsize=FS['x'], color=dark(c, .1))
gx.set_xlim(-.55, len(lab) - .45); gx.set_yticks([0, .2, .4]); gx.set_ylabel('ARI'); grid(gx); gx.tick_params(axis='x', length=0); f.title(3.56, yb, 'f', 'Training data')
fig = f.save('fig5')
