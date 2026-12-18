"""Compare ordinary projection to the global and adaptive background on the same split."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'adaptive_pca_3'))
import score as sc
from inputs import training,TRAIN,split,threadpool_limits,jobs,np,RUN,get,sha
from background import feature
from candidates.normal_pca import NormalBackgroundPCA
import csv
P=HOME/'Retina56/report'
def load(r):
    folder=(TRAIN if r['role']=='normal_fit' else RUN/'prepared')/r['image_id']
    assert sha(folder/'stages.npz')==get(folder/'metadata.json')['stages_sha256']
    with np.load(folder/'stages.npz') as z:return z['filled'],z['fov'],z['matrix']
def maps(r):
    rgb,f,m=load(r)
    pred,err,v=model.reconstruct(rgb,f)
    return dict(fov=f,matrix=m,valid=v[f],plain=err[f],adjusted=feature(rgb,pred,v)[f])
def main():
    global model
    threadpool_limits(2)
    samples=training()
    images,fields,_=zip(*(load(r) for r in samples))
    model=NormalBackgroundPCA(wide=False)
    model.fit(images,fields)
    del images,fields
    print('Fit',len(samples),len(model.components))
    ref,cal=split()
    sc.read=maps
    sc.ZONES=['adjusted']
    noise=sc.spatial(ref)
    def scores(r):
        a=maps(r)
        f=a['fov']
        return f,a['valid'],a['matrix'],[a['plain'],sc.standardized(a['adjusted'],'adjusted',sc.bands(f),f,noise)]
    vals=[scores(r)[3] for r in cal]
    cut=[float(np.quantile(np.concatenate([vs[j] for vs in vals]),.995)) for j in range(2)]
    print('cutoffs',cut)
    dd={r['image_id']:r for r in get(sc.DD/'protocol.json')['rows']}
    rows=[]
    for r in jobs():
        if r['role'] not in ['lesion_confirm','round_holdout']:continue
        f,valid,m,values=scores(r)
        name=r['image_id']
        y=np.zeros(int(f.sum()),bool)
        if r['role']=='lesion_confirm':
            masks,_=sc.ex.truth(dd[name],m,f)
            y=np.logical_or.reduce(list(masks.values()))[f]
        for i,key in enumerate(['plain','adjusted']):
            pred=(values[i]>cut[i])&valid
            t=int((pred&y).sum())
            rows.append(dict(id=name,role=r['role'],method=key,coverage=float(valid.mean()),threshold=cut[i],rank=len(model.components),
                             tp=t,fp=int(pred.sum())-t,fn=int(y.sum())-t,gt=int(y.sum()),
                             dice=2*t/int(y.sum()+pred.sum()) if y.any() else '',field_fpr=float(pred[~y].mean())))
    with (P/'ordinary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ['plain','adjusted']:
        x=[r for r in rows if r['method']==k and r['role']=='lesion_confirm']
        print(k,len(x),np.mean([r['dice'] for r in x]),np.mean([r['coverage'] for r in x]))
if __name__=='__main__':main()
