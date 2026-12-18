"""Compare constrained growth on top of the same AB candidates."""
from protect64 import *
def final_masks(**v):
    q,debug=protect(**v)
    result={}
    total=np.where(v['seed'],1.,v['support']).sum()
    for arm in ARMS:
        m=q['combined',arm]
        parent=q['combined',arm.replace('C','') or 'base']
        for policy in ('balanced','moderate','full'):
            if policy=='full' or 'C' not in arm:
                result[policy,arm]=m
                continue
            new=m&~parent
            core=parent|(v['support']>.25)
            # Limit distance in uncertain fringes, and skip large relative jumps.
            cap=.45 if policy=='balanced' else .22
            near=cv2.dilate(core.astype('u1'),None,iterations=2)>0
            confidence=v['p'][:,:,0]>=(178 if policy=='balanced' else 196)
            growth=new&(near|confidence)
            if growth.sum()>cap*total:
                growth&=confidence&near
            if growth.sum()>cap*total:growth[:]=False
            result[policy,arm]=parent|growth
    return result,debug
if __name__=='__main__':
    ev.refine=final_masks
    rows=[];blocks=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(x,y,_) in enumerate(pool.map(case,TEST),1):
            rows.extend(x);blocks.extend(y)
            if i%50==0:print(i)
    folder=P/'final';folder.mkdir(exist_ok=True)
    write(folder/'photos.csv',rows);write(folder/'blocks.csv',blocks)
    data=summary(rows,blocks)
    write(folder/'summary.csv',data);dump(folder/'metrics.json',data);show([r for r in data if r['arm'] in ['ABC','AC','AB']])

