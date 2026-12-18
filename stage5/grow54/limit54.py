"""Exploratory, after first evaluation. Gate the growth by native added area, never by file ID."""
from summary54 import *
LEVELS=['AC','bright0','bright1']
def sizes54(masks,area):
    return [int((masks[k]&~masks['AC']).sum())/area for k in LEVELS]
def choose_limit54(fractions,limit):
    assert fractions[0]==0 and fractions[1]<=fractions[2]
    return max(j for j,v in enumerate(fractions) if v<=limit)
def field_area54(r):
    a=field44(r['image_id'])
    shape=np.load(C52/r['image_id']/'ed.npy',mmap_mode='r').shape[::-1]
    return int(raw_fov45(a,shape).sum())
def fit_limit54():
    fx.prior.init()
    cfg,chosen=check54()
    assert chosen=='bright' and cfg['chosen']['bright']=='bright1'
    rows=ordered45()[:80]
    def dev(r):
        assert r['role']=='lesion_dev'
        dice=[]
        for g in GRIDS:
            y,labels,f=truth52(r,field44(r['image_id']),g)
            idx,m=read54(r,g)
            pos=y.ravel()[idx]
            n=y.sum()
            dice.append([2*int((m[k]&pos).sum())/(int(m[k].sum())+n) for k in LEVELS])
        return sizes54(m,int(f.sum())),dice
    with ThreadPoolExecutor(3) as pool:frac,measures=zip(*pool.map(dev,rows))
    f=np.array(frac)
    y=np.array(measures)
    assert abs(y[:,:,2].mean()-cfg['performance']['bright']['dice'])<1e-8
    scan=[]
    for pct in [50,75,90,95,100]:
        cap=float(np.percentile(f[:,2],pct))
        use=[choose_limit54(a,cap) for a in frac]
        z=y[np.arange(len(rows)),:,use]
        scan.append(dict(percentile=pct,cap=cap,aligned=float(z[:,0].mean()),native=float(z[:,1].mean()),dice=float(z.mean()),tightened=use.count(1),skipped=use.count(0)))
    selected=max(scan,key=lambda q:(q['dice'],-q['cap']))
    print(scan)
    lock(RES54/'limit_selection.json',dict(source=sha(RES54/'seed_choice.json'),code=sha(__file__),selection=selected,
        design='Post-review sensitivity study. Pick the maximum two-grid development Dice over percentiles of predicted relative growth area.',scan=scan))
def limit54():
    fit_limit54()
    cfg,selected=check54()
    extra=get(RES54/'limit_selection.json')
    rows=get(RES54/'photos.json')
    before=get(OUT/'photos.json')
    old={(r['id'],r['kind'],r['index']):r for r in get(OUT/'lesions.json')}
    ref={r['id']:r for r in before}
    photos={r['image_id']:r for r in cases51()}
    def assess(r):
        item=photos[r['id']]
        _,m=read54(item,'native')
        frac=sizes54(m,field_area54(item))
        level=choose_limit54(frac,extra['selection']['cap'])
        key=LEVELS[level]
        if level==1:
            alt=dict(cfg,spec={**{k:[k] for k in HIGH},'limit':[key]})
            rec,ls=assess54(item,alt,ref,old)
            details={g:rec[g]['limit'] for g in GRIDS}
            q={(v['kind'],v['index']):v['limit'] for v in ls}
        else:
            details={g:r[g]['AC' if not level else 'bright'] for g in GRIDS}
            q={}
        return dict(id=r['id'],role=r['role'],level=level,added_fraction=frac[level],full_fraction=frac[2],**details),q
    with ThreadPoolExecutor(3) as pool:results=list(pool.map(assess,rows))
    out=[x[0] for x in results]
    byid={x['id']:(x['level'],data) for x,data in results}
    ll=get(RES54/'lesions.json')
    for v in ll:
        n,t=byid[v['id']]
        v['limit']=t[v['kind'],v['index']] if n==1 else v['AC' if n==0 else 'bright']
        assert v['AC']<=v['limit']<=v['bright']
    summary={}
    for group in ROLES52:
        rr=subset52(out,group)
        s=summary[group]=dict(n=len(rr),tiers=[sum(r['level']==j for r in rr) for j in range(3)])
        for g in GRIDS:
            vals=[r[g] for r in rr]
            s[g]={k:float(np.mean([v[k] for v in vals if k in v])) for k in sorted(set().union(*(v.keys() for v in vals)))}
            s[g]['added_fp']=sum(v['new_fp'] for v in vals)
            s[g]['added_tp']=sum(v['new_tp'] for v in vals)
        if group!='round_holdout':
            tiny=[v for v in subset52(ll,group) if v['scale']=='tiny' and v['kind']=='EX']
            s['tiny']=dict(hits=sum(v['limit']>0 for v in tiny),quarter=sum(4*v['limit']>=v['size'] for v in tiny))
            s['delta']=paired([r['aligned']['dice']-ref[r['id']]['aligned']['standard']['AC']['dice'] for r in rr])
    save(RES54/'limit_summary.json',summary)
    save(RES54/'limit_photos.json',out)
    write54('limit_photos.csv',[dict(id=r['id'],role=r['role'],level=r['level'],full_fraction=r['full_fraction'],added_fraction=r['added_fraction'],grid=g,**r[g]) for r in out for g in GRIDS])
    write54('limit_lesions.csv',[{k:q[k] for k in ('id','kind','index','size','scale','AC','bright','limit')} for q in ll])
    print('limit',extra['selection'],summary['DDR']['aligned']['dice'],summary['DDR']['tiny'],summary['round_holdout']['native'])
if __name__=='__main__':limit54()
