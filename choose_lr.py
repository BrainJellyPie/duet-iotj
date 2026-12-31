"""Maximum learning rate of each comparison network: the better one of the runs of design.py in the design homes. Writes cache/lr.json. usage: choose_lr.py"""
from lab import *
import glob
best = {}; key = {n.replace(' ', ''): n for n in M.NEURAL}
for f in glob.glob(CACHE + 'design/*_base_800_*_0.json'):
    n, _, _, lr, _ = os.path.basename(f)[:-5].rsplit('_', 4); o = json.load(open(f)); best.setdefault(key[n], {})[float(lr)] = (o.get('flow') or o['best'])[0]
LR = {n: max(v, key=v.get) for n, v in sorted(best.items())}; LR['Duet'] = 2e-3; json.dump(LR, open(CACHE + 'lr.json', 'w'), indent=1); print(best, LR)
