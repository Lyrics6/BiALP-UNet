from pathlib import Path
import sys,os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'experiments64'))
from common64 import *
from statistics import mean
from collections import Counter
CASES=get(P/'records.json')
TEST65=[r for r in CASES if r['role']!='cal']
EXTRA=[r for r in CASES if r['role']=='cal']
TRAIN=FIT+EXTRA
NORMS=[r for r in get('lesion_extension/active_manifest_v2.json')['rows'] if r['role']=='normal_fit']
assert len(TRAIN)==439 and len(TEST65)==212 and len(NORMS)==124
assert len(set(r['digest'] for r in ROWS+TEST65[-116:]))==591
assert not {r['sha256'] for r in NORMS}&{r['digest'] for r in ROWS+TEST65[-116:]}
assert sha(H/'split.json')==get(P/'final/checks.json')['split']
def rgb(r):
    assert sha(r['image'])==r['digest']
    return decode(r['image'])[:,:,::-1].copy()
def shrink(a,size):
    h,w=a.shape[:2];s=size/max(h,w)
    return cv2.resize(a,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
def reduced(a):
    z=cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA)
    v=(z[:,:,0]>24)&(z[:,:,1]>10)
    g=z[:,:,1].astype('f')
    g=(g-g[v].mean())/max(g[v].std(),14)
    return np.stack([g.clip(-3,3)*v,v],0).astype('f')

