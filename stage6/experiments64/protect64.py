"""Post-ablation safeguard: adapt review strength using only frozen prediction burden."""
from evaluate64 import *
import evaluate64 as ev
def protect(**v):
    masks,rec=refine(**v)
    area=v['support'].mean()
    burden=np.where(v['seed'],1.,v['support']).mean()
    res={}
    for level,heavy in [('wide',area>=.002),('combined',area>=.002 or burden>=.012),('burden',burden>=.01),('selective',area>=.004 or burden>=.018)]:
        for a in ARMS:
            if a=='base':q=v['seed']
            elif heavy:
                # In high-burden cases, keep old candidates and let the classifier
                # screen the proposed additions. Moderate growth if confidence is low.
                q=masks['mid',a]|v['seed']
                if 'B' in a:
                    b=masks['recall','B']&~v['seed']
                    if 'A' in a:
                        # Allow seeds with independent previous evidence.
                        b=b&(v['wide']|(v['p'][:,:,0]>=218))
                    q=q|b
                if level=='wide':q=masks['recall',a]|v['seed']|q
            else:
                q=masks['strict',a]
                if level!='wide' and 'A' in a and 'B' in a:
                    # Require a second source in low-burden images.
                    q=q&(masks['strict',a.replace('B','')]|v['wide'])
            res[level,a]=q
    return res,rec
if __name__=='__main__':
    ev.refine=protect
    rows=[];blocks=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(x,y,_) in enumerate(pool.map(case,TEST),1):
            rows.extend(x);blocks.extend(y)
            if i%50==0:print(i)
    folder=P/'protected';folder.mkdir(exist_ok=True)
    write(folder/'photos.csv',rows);write(folder/'blocks.csv',blocks)
    data=summary(rows,blocks)
    write(folder/'summary.csv',data);dump(folder/'metrics.json',data);show([r for r in data if r['arm'] in ['ABC','AC','AB']])

