from refine64 import *
from baseline64 import TEST,old_mask,mapping,native
from statistics import mean
WEEK={(r['id'],r['kind'],int(r['index'])) for r in table(BASE/'lesions.csv') if r['kind']=='HE' and int(r['low6'])}
PRIOR={(r['id'],r['kind'],int(r['index'])):int(r['hit']) for r in table(OUT/'policy/blocks.csv') if r['arm']=='guard'}
def objects(r,v):
    if r['role']!='TJ':return []
    old,_=old_mask(r)
    h,w=v['seed'].shape
    iy=mapping(len(old),h)*w;ix=mapping(old.shape[1],w)
    result=[]
    for typ,a in zip(KINDS,labels(r)):
        n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(a),connectivity=8)
        for j in range(1,n):
            x,y,bw,bh,area=map(int,st[j])
            m=z[y:y+bh,x:x+bw]==j
            fixed=old[y:y+bh,x:x+bw]
            t0=int((fixed&m).sum())
            yy,xx=np.where(m&~fixed)
            cells,cnt=np.unique(iy[yy+y]+ix[xx+x],return_counts=True)
            triple=r['key'],typ,j
            t=t0+int(cnt[v['seed'].ravel()[cells]].sum())
            if triple in PRIOR:assert PRIOR[triple]==t
            result.append((typ,j,area,t0,t,cells,cnt,triple in PRIOR,triple in WEEK))
    return result
def case(r):
    k=r['key'];v=inputs(r)
    masks,debug=refine(**v)
    with np.load(R/(k+'.npz')) as a:
        p0,t0,g,f=map(int,a['fixed']);free=a['free'];truth=a['truth']
    obj=objects(r,v)
    rows=[];blocks=[]
    for (level,arm),m in masks.items():
        pred=p0+int(free[m].sum());tp=t0+int(truth[m].sum());fp=pred-tp
        hit=good=lost=found=all_tp=0
        for typ,j,area,fixed,before,cells,cnt,large,weak in obj:
            t=fixed+int(cnt[m.ravel()[cells]].sum())
            all_tp+=t;hit+=int(t>0);good+=int(t*4>=area)
            lost+=int(before>0 and t==0);found+=int(before==0 and t>0)
            if large:
                blocks.append(dict(id=k,fold=r['fold'],arm=arm,level=level,kind=typ,index=j,weak=int(weak),area=area,before=before,hit=t,coverage=t/area))
        if obj:assert all_tp==tp
        rows.append(dict(id=k,fold=r['fold'],group=r['role'],arm=arm,level=level,gt=g,field=f,tp=tp,fp=fp,recall=tp/max(1,g),precision=tp/max(1,pred),dice=2*tp/max(1,g+pred),fp_area=fp/f,touched=hit,ge25=good,lost=lost,found=found))
    return rows,blocks,[dict(id=k,area=row[0],score=row[1],protected=row[2],legacy_score=row[3],support=row[4]) for row in debug]
def summary(photos,blocks):
    result=[]
    for level,arm in dict.fromkeys((p['level'],p['arm']) for p in photos):
        records=[p for p in photos if p['level']==level and p['arm']==arm]
        b=[r for r in blocks if r['level']==level and r['arm']==arm]
        assert len(b)==100 and sum(o['weak'] for o in b)==6
        out=dict(level=level,arm=arm)
        for g,n in [('TJ',60),('DDR84',84),('ddr',20),('normal32',32),('normal',16)]:
            sel=[p for p in records if p['group']==g];assert len(sel)==n
            for key in ['recall','precision','dice','fp_area']:
                out[g+'_'+key]=mean(p[key] for p in sel)
            if g=='TJ':
                for key in ['touched','ge25','lost','found','tp','fp']:out[key]=sum(p[key] for p in sel)
        for k in ['large','weak','HE','SE']:
            sub=[r for r in b if k=='large' or k=='weak' and r['weak'] or r['kind']==k]
            out[k+'_hits']=sum(q['hit']>0 for q in sub)
            out[k+'_25']=sum(q['coverage']>=.25 for q in sub)
            out[k+'_cov']=sum(q['hit'] for q in sub)/sum(q['area'] for q in sub)
        result.append(out)
    return result
def show(data):
    for r in data:
        print(r['level'],r['arm'],*[round(r[k]*100,2) for k in ['TJ_recall','TJ_precision','TJ_dice','DDR84_recall','DDR84_precision','DDR84_dice','ddr_precision','normal32_fp_area','normal_fp_area']],*[r[k] for k in ['touched','lost','large_hits','large_25','weak_hits']])
if __name__=='__main__':
    rows=[];blocks=[];debug=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(x,y,z) in enumerate(pool.map(case,TEST),1):
            rows.extend(x);blocks.extend(y);debug.extend(z)
            if i%50==0:print(i)
    write(P/'photos.csv',rows);write(P/'blocks.csv',blocks);write(P/'candidates.csv',debug)
    data=summary(rows,blocks)
    write(P/'summary.csv',data);dump(P/'metrics.json',data);show(data)

