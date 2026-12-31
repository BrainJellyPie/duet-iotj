"""Three times as many training steps for the comparison networks, first group of homes. usage: longer.py 'name;name' 3"""
import sys, json, time
from lab import *
H = load_homes(); d, F_ = split_homes(H.names); T = tables(H, H.names); LR = setting('lr.json'); k = int(sys.argv[2]); tr = d + [h for i, q in enumerate(F_) if i for h in q]; W, hs = testset(H, F_[0], 32, 21); V = pack(W, [T.ix[h] for h in hs]); t0 = time.time(); P = pool(H, tr, 1500 * k * 16, 7, T); print('pool %.0fs' % (time.time() - t0), flush=True)
for n in sys.argv[1].split(';'):
    torch.manual_seed(0); net = M.make(n); t0 = time.time(); fit(net, P, T, 1500 * k, lr=LR.get(n, 2e-3), seed=0); q = score(predict(net.split, V, T, pairs=getattr(net, 'pairs', True)), V['y'])[:, 0].reshape(10, 32).mean(1); o = score(np.load(CACHE + f'main/homes_0_0_{n}.npz'.replace(' ', '_'))['test'], V['y'])[:, 0].reshape(10, 32).mean(1); print(n, 'steps', 1500 * k, 'ARI %.3f' % q.mean(), 'before %.3f' % o.mean(), '%.0fs' % (time.time() - t0), flush=True)
print('Duet', score(np.load(CACHE + 'main/homes_0_0_Duet.npz')['test'], V['y'])[:, 0].mean().round(3))
