"""Shared look and layout of the seven figures. Every position is given in inches on the printed page.
`python figures/fig1.py` ... `python figures/fig7.py` write fig1.pdf ... fig7.pdf beside the scripts; figN_data.json holds the plotted numbers and is written by figure_data.py."""
import glob, json, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap as LSC, Normalize, to_rgb, to_hex
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
W = 7.16                                                    # insertion width: the two-column text width of the journal, in inches
BM = .280                                                   # room below an axis for tick labels and axis label
FS = dict(t=8.4, l=7.8, s=7.2, x=7.0)                       # title, axis label, note, tick; body text is 10 pt
_ttf = sorted(glob.glob(HERE + '/Inter_*.ttf'))
if _ttf:                                                    # the TrueType files beside this script win over any installed Inter
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != 'Inter']; [fm.fontManager.addfont(f) for f in _ttf]
INK, GREY, RULE, GRID = '#22252b', '#7d838d', '#3b3f46', '#e4e1d9'
INDIGO, OCHRE, CARMINE, CELADON, PLUM, SLATE = '#2a4f7f', '#b98322', '#9e2a3b', '#659078', '#6a4b78', '#5b6778'
matplotlib.rcdefaults()
_have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({'font.family': [n for n in ('Inter', 'Helvetica', 'Arial', 'DejaVu Sans') if n in _have][:1], 'font.size': FS['l'], 'axes.labelsize': FS['l'], 'axes.labelpad': -1.1, 'xtick.labelsize': FS['x'], 'ytick.labelsize': FS['x'], 'legend.fontsize': FS['x'], 'legend.frameon': False, 'legend.handlelength': 1.7, 'legend.handletextpad': .45, 'legend.columnspacing': 1., 'legend.borderaxespad': .1, 'legend.borderpad': .1, 'legend.labelspacing': .22,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': RULE, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': RULE, 'ytick.color': RULE, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': .55, 'ytick.major.width': .55, 'xtick.major.pad': .3, 'ytick.major.pad': 1.6, 'ytick.alignment': 'center',
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic', 'mathtext.bf': 'Inter:bold', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 200})
SEQ = LSC.from_list('seq', ['#fdfbf5', '#f1e3c1', '#e0b777', '#c77f4e', '#9d3f3f', '#5a2340']); DIV = LSC.from_list('div', ['#2a4f7f', '#7fa0bf', '#dfe7ee', '#fbfaf6', '#f0dcc8', '#c9804f', '#8e2a34'])
BLUE = LSC.from_list('blue', ['#fbfcfd', '#d6e1ea', '#9db9cf', '#5b86ab', '#2a4f7f', '#14304f'])
WARM = LSC.from_list('warm', ['#fcfaf4', '#f6ead2', '#f0d8b2', '#e8c09b', '#dea58d']); COOL = LSC.from_list('cool', ['#f7f9fb', '#e3ebf2', '#cbd9e5', '#adc4d6'])   # pale tables that carry dark numbers
# color, marker, and line pattern of every method: the same three in all figures
METHOD = {'Duet': (CARMINE, 'o', '-'), 'Factorial semi-Markov': ('#2f6489', 's', '-'), 'Hypothesis tracking': ('#5a8ba8', '^', (0, (5, 1.3))), 'Markov, greedy': ('#7791a3', '>', '-'), 'sMRT tracker': ('#70804a', 'v', (0, (4, 1.2, 1, 1.2))), 'Nearest sensor': ('#8c965f', 'p', '-'), 'One resident': (GREY, 'o', '-'), 'Deep clustering': ('#5c3d69', 'D', (0, (1.6, 1.1))), 'Link classifier': ('#8d679c', 'P', (0, (3, 1, 1, 1, 1, 1))), 'Behavior cloning': ('#a37fb0', 'h', '-'), 'DPRNN': ('#a5672b', 'X', (0, (2.6, 1.3))), 'TF-GridNet': ('#b3803f', '<', '-'), 'Conv-TasNet': ('#a08a62', 'd', '-'), 'Graph Transformer': ('#7d6a4d', '*', '-')}
SHORT = {'Factorial semi-Markov': 'Factorial model', 'Hypothesis tracking': 'Hypothesis tracker', 'Markov, greedy': 'Greedy tracker', 'sMRT tracker': 'sMRT', 'Graph Transformer': 'Pair Transformer'}   # the names used in the text
MSIZE = {'o': 1., 's': .92, '^': 1.1, '>': 1.1, 'v': 1.1, 'p': 1.15, 'D': .85, 'P': 1.15, 'h': 1.1, 'X': 1.15, '<': 1.1, 'd': 1.05, '*': 1.45}


def data(n): return json.load(open(f'{HERE}/fig{n}_data.json', encoding='utf-8'))
def arr(x): return np.array([np.nan if v is None else v for v in x], float) if not (len(x) and isinstance(x[0], list)) else np.array(x, float)
def tint(c, f=.85): r = np.array(to_rgb(c)); return to_hex(r + (1 - r) * f)
def dark(c, f=.25): return to_hex(np.array(to_rgb(c)) * (1 - f))


class Sheet:
    """a page strip of the insertion width; x and y in inches from the lower left corner"""
    def __init__(s, h): assert h <= W * 9 / 21, 'taller than 21:9'; s.h = h; s.fig = plt.figure(figsize=(W, h))
    def ax(s, x, y, w, h, **k): return s.fig.add_axes([x / W, y / s.h, w / W, h / s.h], **k)
    def text(s, x, y, t, **k): return s.fig.text(x / W, y / s.h, t, **{'fontsize': FS['s'], 'va': 'baseline', **k})
    def title(s, x, y, letter, t): s.text(x, y, letter, fontsize=9, fontweight='bold'); return s.text(x + .145, y, t, fontsize=FS['t'], fontweight='semibold')
    def keys(s, x, y, items, gap=.12, size=None):
        """marker keys on one line that ends at x; items are (marker, color, open?, text)"""
        size = size or FS['x']; r = s.fig.canvas.get_renderer()
        for m, c, hollow, t in items[::-1]:
            q = s.text(x, y, t, fontsize=size, ha='right', color=INK); w = q.get_window_extent(r).width / s.fig.dpi; x -= w + .065
            s.fig.add_artist(Line2D([x / W], [(y + .034) / s.h], marker=m, ms=4.2 if m != 'x' else 3.8, mfc='white' if hollow else c, mec=c if (hollow or m == 'x') else 'none', mew=.9, ls='none')); x -= .05 + gap
    def save(s, name):
        for a in s.fig.axes:                                # tick numbers need less room below an axis than beside it
            if hasattr(a, 'yaxis') and a.yaxis.labelpad == plt.rcParams['axes.labelpad']: a.yaxis.labelpad = .7
        s.fig.savefig(f'{HERE}/{name}.pdf')
        if os.environ.get('FIG_PNG'): s.fig.savefig(os.path.join(os.environ['FIG_PNG'], name + '.png'), dpi=400)
        return s.fig


def curve(ax, x, y, m, band=None, lw=None, label=None, ms=None, fill=True):
    """one method as a line; Duet is heavier, and markers and dash patterns repeat what the color says"""
    c, k, ls = METHOD[m]; w = m == 'Duet'; band = arr(band) if band is not None else None
    if band is not None and fill: ax.fill_between(x, band[0], band[1], color=c, alpha=.17 if w else .10, lw=0, zorder=2)
    return ax.plot(x, y, color=c, lw=lw or (1.7 if w else 1.05), ls=ls, marker=k, ms=(ms or (3.7 if w else 3.3)) * MSIZE[k], mec='white', mew=.4, zorder=5 if w else 3, label=label or SHORT.get(m, m))[0]
def grid(ax, axis='y'): (ax.yaxis if axis == 'y' else ax.xaxis).grid(True, color=GRID, lw=.45); ax.set_axisbelow(True)
def bold(t, c=CARMINE): t.set_color(c); t.set_fontweight('bold')
