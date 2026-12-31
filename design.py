"""Runs in the design homes. Train on the 50 homes of the main comparison, score windows of the 13 design homes.
usage: design.py 'name|kwargs|steps|lr|seed' ..."""
import sys, json, os, time
from lab import *
import classic as K
OUT = CACHE + 'design/'; os.makedirs(OUT, exist_ok=True)
H = load_homes(); d, F_ = split_homes(H.names); tr = [h for f in F_ for h in f]; T = tables(H, H.names)
W, hs = testset(H, d, 32, 11); V = pack(W, [T.ix[h] for h in hs]); PO = {}
for a in sys.argv[1:]:
    n, kw, st, lr, sd = a.split('|'); st = int(st); tag = f'{n}_{kw or "base"}_{st}_{lr}_{sd}'.replace(' ', '')
    if os.path.exists(OUT + tag + '.json'): continue
    kw_ = eval(f'dict({kw})'); net_kw = {k: v for k, v in kw_.items() if k in ('rhythm', 'pairs', 'ends', 'off')}; data_kw = {k: v for k, v in kw_.items() if k in ('shift', 'lo')}
    key = (st, tuple(sorted(data_kw.items())))
    if key not in PO: PO.clear(); PO[key] = pool(H, tr, st * 16, 1234 + int(sd), T, **data_kw)
    torch.manual_seed(int(sd)); net = M.Duet(**net_kw) if n == 'Duet' else M.make(n); t0 = time.time(); fit(net, PO[key], T, st, lr=float(lr), seed=int(sd)); R = {}
    if n == 'Duet':
        for how in ('risk', 'best', 'greedy'): R[how] = score(predict(lambda f: net.split(f, how, 500) if how == 'risk' else net.split(f, how), V, T), V['y'])
        q = [0., 0.]
        with torch.no_grad():
            for i in range(0, len(V['h']), 32):
                f = feats(V, T, np.arange(i, min(i + 32, len(V['h'])))); q += np.array([C_[0].sum().item() / 128 for C_ in [M.C.nll(*z, f['y']) for z in ([net(f)[0], net(f)[-1]])]])
        R['nll'] = q / len(V['h'])
    elif n == 'Link classifier': R = {'flow': score(predict(lambda f: net.split(f, True), V, T), V['y']), 'greedy': score(predict(lambda f: net.split(f, False), V, T), V['y'])}
    else: R['best'] = score(predict(net.split, V, T), V['y'])
    o = {k: np.round(v.mean(0) if v.ndim == 2 else v, 4).tolist() for k, v in R.items()}; json.dump(o, open(OUT + tag + '.json', 'w')); torch.save(net.state_dict(), OUT + tag + '.pt'); print(tag, o, '%.0fs' % (time.time() - t0), flush=True)
