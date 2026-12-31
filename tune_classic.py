"""Grid search of the parameters of the trackers in the 13 design homes. Writes cache/classic_cfg.json. usage: tune_classic.py"""
from lab import *
import classic as K, itertools, json
H=load_homes();d,F_=split_homes(H.names);tr=[h for f in F_ for h in f];TB=K.solo_table(H,tr);T=tables(H,H.names,TB);W,hs=testset(H,d,32,11);V=pack(W,[T.ix[h] for h in hs])
f=feats(V,T);best={}
def go(n,cfg): return np.mean([ari(p,y) for p,y in zip(K.run(n,f,T,TB,cfg),V['y'])])
def tune(n,grid):
    R=[(go(n,dict(zip(grid,v))),dict(zip(grid,v))) for v in itertools.product(*grid.values())];R.sort(key=lambda r:-r[0]);print(n,'%.4f'%R[0][0],R[0][1],'| worst %.4f'%R[-1][0],flush=True);best.update(R[0][1])
tune('Nearest sensor',dict(tau=[0,.002,.005,.01,.02,.05,.1]))
tune('sMRT tracker',dict(q=[.001,.003,.01,.03,.1,.3],r=[.01,.03,.1,.3,1.]))
tune('Markov, greedy',dict(g_lag=[0,1.,2.],g_rh=[0,.5,1.,2.],g_b0=[-9.,-7.,-5.,-3.]))
tune('Hypothesis tracking',dict(h_lag=[0,1.,2.],h_rh=[0,.5,1.,2.],h_b0=[-9.,-7.,-5.]))
tune('Factorial semi-Markov',dict(f_lag=[0,1.,2.],f_rh=[0,.5,1.,2.,3.],f_b0=[-9.,-7.,-5.,-3.]))
json.dump(best,open(CACHE+'classic_cfg.json','w'));print(best)
