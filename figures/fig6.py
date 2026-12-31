"""Figure 6: changed conditions with unchanged networks."""
from figlib import *
D = data(6); f = Sheet(1.52); yt = f.h - .118; h = f.h - .30 - BM
S6 = [('Duet', 'Duet'), ('Link classifier', 'Link classifier'), ('DPRNN', 'DPRNN'), ('Deep clustering', 'Clustering'), ('Hypothesis tracking', 'Hypotheses'), ('Factorial semi-Markov', 'Factorial')]
w, g0 = 1.235, .125
for i, (key, lab, t) in enumerate((('missed', 'events lost (%)', 'Lost events'), ('false', 'false events added (%)', 'False events'), ('sensors', 'sensors removed (%)', 'Fewer sensors'), ('length', 'events in the window', 'Window length'), ('history', 'days of anonymous log', 'Length of the log'))):
    d = D[key]; ax = f.ax(.40 + i * (w + g0), BM, w, h); H = [curve(ax, arr(d[k][0]), arr(d[k][1]), m, d['band'] if m == 'Duet' else None) for m, k in S6]
    if key == 'false': H[3].set_zorder(6)
    ax.set_xlim(d['xlim']); ax.set_ylim(0, .56); ax.set_yticks([0, .2, .4]); ax.set_xlabel(lab); grid(ax)
    if d['ticks']: ax.set_xticks(range(len(d['ticks']))); ax.set_xticklabels(d['ticks'])
    if i: ax.set_yticklabels([])
    else: ax.set_ylabel('ARI')
    f.title(.02 if i == 0 else .40 + i * (w + g0) - .03, yt, 'abcde'[i], t)
f.fig.legend(H, [SHORT.get(m, m) for m, _ in S6], ncol=6, loc='center', bbox_to_anchor=(.525, (f.h - .215) / f.h), columnspacing=1.9, handlelength=2.0)
fig = f.save('fig6')
