"""Exact native-resolution object counts and pixel metrics without resizing annotation masks."""
from fusion63 import *
import sys
weak={(r['id'],r['kind'],int(r['index'])) for r in table(BASE/'lesions.csv') if r['kind']=='HE' and int(r['low6'])}
prior={r['id']:r for r in table(H/'combine/photos.csv') if r['arm']=='recall'}
def measure(r):
    k=r['key']
    old,field,gt,labels=reference(r)
    base=mask_at(H/'masks/recall'/(k+'.png'))
    h,w=gt.shape
    assert not (old&~base).any()
    masks=variants(r,'--a' in sys.argv,base,field)
    sh,sw=masks['base'].shape
    rows=[];blocks=[]
    iy=mapping(h,sh)*sw;ix=mapping(w,sw)
    def counts(m):
        y,x=m.nonzero()
        return np.bincount(iy[y]+ix[x],minlength=sh*sw)
    total=np.outer(np.bincount(iy//sw),np.bincount(ix)).ravel()
    remaining=total-counts(base)
    truth=counts(gt&~base)
    obj=[]
    if r['role']=='TJ':
        with Image.open(r['ann']) as im:a=np.array(im)
        for c,kind in enumerate(['EX','HE','MA','SE'],1):
            n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(a==c),connectivity=8)
            for j in range(1,n):
                x,y,bw,bh,area=map(int,st[j])
                core=z[y:y+bh,x:x+bw]==j
                fixed=base[y:y+bh,x:x+bw]
                before=int(np.sum(fixed&core))
                cy,cx=np.where(core&~fixed)
                cells,weight=np.unique(iy[cy+y]+ix[cx+x],return_counts=True)
                large=kind in ('HE','SE') and area>math.pi*(25*max(h,w)/960)**2
                obj.append((kind,j,area,large,before,cells,weight))
            del z
    g=int(gt.sum());p0=int(base.sum());t0=int(gt[base].sum());f=int(field.sum())
    assert (g,p0,t0,f)==tuple(int(prior[k][m]) for m in ('gt','pred','tp','field'))
    for name,m in masks.items():
        idx=np.flatnonzero(m)
        plus=int(remaining[idx].sum());gain=int(truth[idx].sum())
        tp=t0+gain;p=p0+plus;fp=p-tp
        touched=good=hits=0
        for kind,j,area,large,before,cells,weight in obj:
            hit=before+int(weight[m.ravel()[cells]].sum())
            hits+=hit
            touched+=int(hit>0);good+=int(hit*4>=area)
            if large:
                blocks.append(dict(arm=name,id=k,fold=r['fold'],kind=kind,index=j,area=area,before=before,hit=hit,coverage=hit/area,weak=int((k,kind,j) in weak)))
        if obj:assert hits==tp
        rows.append(dict(arm=name,id=k,group=r['role'],fold=r['fold'],gt=g,field=f,tp=tp,fp=fp,added_tp=gain,added_fp=plus-gain,
                         recall=tp/max(1,g),precision=tp/max(1,p),dice=2*tp/max(1,p+g),fp_area=fp/f,n=len(obj),touched=touched,good=good))
    return rows,blocks
def summary(rows,blocks):
    data=[]
    for name in dict.fromkeys(r['arm'] for r in rows):
        photos=[r for r in rows if r['arm']==name]
        tj=[r for r in photos if r['group']=='TJ']
        b=[r for r in blocks if r['arm']==name]
        assert len(tj)==60 and sum(r['n'] for r in tj)==2165 and len(b)==100
        out=dict(arm=name,**{k:mean(tj,k) for k in ('recall','precision','dice','fp_area')},
            **{k:sum(r[k] for r in tj) for k in ('touched','good','added_tp','added_fp')})
        for cat in ['all','weak','HE','SE','miss']:
            sel=[r for r in b if cat=='all' or r['kind']==cat or cat=='weak' and r['weak'] or cat=='miss' and not r['before']]
            out[cat+'_hits']=sum(r['hit']>0 for r in sel)
            out[cat+'_25']=sum(r['coverage']>=.25 for r in sel)
            out[cat+'_cov']=sum(r['hit'] for r in sel)/sum(r['area'] for r in sel)
        for g in ['normal','ddr']:
            sel=[r for r in photos if r['group']==g]
            for k in ['recall','precision','fp_area']:out[g+'_'+k]=mean(sel,k)
        data.append(out)
    return data
if __name__=='__main__':
    rs=[r for r in sources() if r['role']!='cal']
    rows=[];blocks=[]
    with ThreadPoolExecutor(3) as pool:
        for j,(x,b) in enumerate(pool.map(measure,rs)):
            rows.extend(x);blocks.extend(b)
            if j%25==24:print(j+1)
    data=summary(rows,blocks)
    folder=OUT/'phaseA' if '--a' in sys.argv else OUT
    folder.mkdir(exist_ok=True)
    write(folder/'photos.csv',rows);write(folder/'blocks.csv',blocks);write(folder/'summary.csv',data)
    dump(folder/'metrics.json',data)
    for d in data:
        if '_' not in d['arm']:print(d['arm'],*[round(d[k]*100,3) for k in ['recall','precision','fp_area','ddr_precision','normal_fp_area']],*[d[k] for k in ['touched','all_hits','all_25','weak_hits','miss_25']])

