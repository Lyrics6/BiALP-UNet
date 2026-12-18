from propose65 import *
from measure65 import *
def one(r):
    q=maps(r)
    assert len(q)==13,r['key']
    cx=context(*cached(r))
    return evaluate(r,ablate(q,cx,True))
if __name__=='__main__':
    rows=[];rec=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(a,b) in enumerate(pool.map(one,TEST65[:60]),1):
            rows+=a;rec+=b
            if i%20==0:print(i)
    report(D/'ablation',rows,rec)

