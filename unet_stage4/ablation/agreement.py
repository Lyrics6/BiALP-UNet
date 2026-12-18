"""Exploratory follow-up to A and B. Keep the primary factorial table unchanged."""
from factorial import *
OUT=ROOT/'agreement'
# Restrict sparse additions by image area. Require both branches for every addition.
LEVELS=[.45,.50,.55,.60,.65,.70]
CAPS=[.0001,.00025,.0005,.001]
def ranked(a,cut):
    v=a['specialist']
    d=a['dark']
    ids=np.flatnonzero((d>cut)&(v>min(LEVELS)))
    merit=d[ids]*v[ids]
    return ids[np.argsort(-merit,kind='stable')]
def candidates(a,order,level,cap):
    out=np.zeros_like(a['dark'],bool)
    n=int(len(out)*cap)
    out[order[a['specialist'][order]>level][:n]]=True
    return out
def add(a,cfg):
    return candidates(a,ranked(a,cfg['B']),cfg['level'],cfg['cap'])
def tune():
    original=get(ROOT/'early.json')
    rows=[r for r in old.cohorts() if r['role']=='lesion_dev']
    assert len(rows)==80
    lock(OUT/'design.json',dict(code=sha(__file__),B=original['B'],levels=LEVELS,caps=CAPS,
        origin='Exploratory after inspecting A/B. Require dark signal and specialist simultaneously. No independent A additions.',
        selection='Develop 80 only. Maximize mean MA/HE recall with Dice >= baseline minus 0.002. If infeasible choose highest Dice. Transfer fixed choices to C unchanged.'))
    results=[]
    for r in rows:
        a=read_scores(r,False)
        y,labels=prior.truth(r,a)
        base=choices(a,original)['base']
        order=ranked(a,original['B'])
        val={'base':measure(y,labels,base)}
        for i,level in enumerate(LEVELS):
            for j,cap in enumerate(CAPS):
                v=base|candidates(a,order,level,cap)
                val[f'{i}_{j}']=measure(y,labels,v)
        results.append(dict(stats=val,annotated=int(y.sum())))
    stats=group(results,list(val))['stats']
    need=stats['base']['dice']-.002
    feasible=[k for k,v in stats.items() if k!='base' and v['dice']>=need]
    def rank(k):
        s=stats[k]
        return (s['HE_recall']+s['MA_recall'],s['dice'])
    best=max(feasible,key=rank) if feasible else max(list(stats)[1:],key=lambda k:stats[k]['dice'])
    i,j=map(int,best.split('_'))
    cfg=dict(level=LEVELS[i],cap=CAPS[j],B=original['B'],design=sha(OUT/'design.json'),best=best,feasible=bool(feasible),dev=stats)
    lock(OUT/'selection.json',cfg)
    print('Chosen',LEVELS[i],CAPS[j],stats[best])
def score_all(guided):
    cfg=get(OUT/'selection.json')
    assert cfg['design']==sha(OUT/'design.json') and get(OUT/'design.json')['code']==sha(__file__)
    main_cfg=config() if guided else get(ROOT/'early.json')
    rows=[]
    for r in old.cohorts():
        a=read_scores(r,guided)
        y,labels=prior.truth(r,a)
        predicted=choices(a,main_cfg)
        v=add(a,cfg)
        assert v.mean()<=cfg['cap']
        stats={k:measure(y,labels,predicted[k]|v) for k in (['base','C'] if guided else ['base'])}
        rows.append(dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),pixels=len(y),stats=stats))
    dest=OUT if guided else OUT/'early'
    lock(dest/'per_photo.json',rows)
    summ={}
    for role in ['lesion_dev','lesion_confirm','previous120','fresh','round_holdout']:
        rr=[r for r in rows if r['role']==role or (role=='previous120' and r['role'].startswith('lesion'))]
        summ[role]=group(rr,list(stats))
        for k,v in summ[role]['stats'].items():
            v.pop('recovered',None)
            v.pop('lost',None)
            print(role,k,{m:round(v[m],6) for m in ['dice','recall','precision','MA_recall','HE_recall','misses','field_fpr'] if m in v})
    lock(dest/'summary.json',summ)
if __name__=='__main__':
    prior.init()
    if 'early' in sys.argv:tune()
    score_all('early' not in sys.argv)
