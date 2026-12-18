"""Pooled area, within-zone rates, native components and per-photo sensitivity."""
from measure51 import *
COHORTS=['fresh','lesion_confirm','DDR','round_holdout']
def subset51(rows,g):
    return [r for r in rows if (r['role']!='round_holdout' if g=='DDR' else r['role']==g)]
def ratio(a,b):return a/b if b else None
def total(rows,k):return sum(r[k] for r in rows)
def mean51(nums):
    return float(np.mean(nums)) if nums else None
def frac51(rows,a,b):
    data=defaultdict(lambda:[0,0])
    for r in rows:
        d=data[r['id']]
        d[0]+=r[a];d[1]+=r[b]
    return mean51([x/y for x,y in data.values() if y])
def objects_summary(rows):
    n=len(rows)
    missed=total(rows,'zero')
    return dict(n=n,photos=len({z['id'] for z in rows}),missed=missed,miss=ratio(missed,n),under25=total(rows,'under25'),
        low=ratio(total(rows,'under25'),n),pixel_miss=ratio(total(rows,'visible')-total(rows,'hit'),total(rows,'visible')),
        macro_pixel_miss=1-frac51(rows,'hit','visible') if n else None,macro_miss=mean51([np.mean([r['zero'] for r in rows if r['id']==rid]) for rid in set(z['id'] for z in rows)]),
        fn=total(rows,'visible')-total(rows,'hit'),missed_area=total([z for z in rows if z['zero']],'visible'))
def byzone51(rr,mode):
    out={}
    for k in rr[0][mode]:
        blocks=[r[mode][k] for r in rr]
        a,gt,fp,fn=[total(blocks,m) for m in ['area','gt','fp','fn']]
        allz=[r[mode]['all'] for r in rr]
        area,targets,FP,FN=[total(allz,m) for m in ['area','gt','fp','fn']]
        out[k]=dict(area=a,gt=gt,fp=fp,fn=fn,area_share=ratio(a,area),target_share=ratio(gt,targets),
            fp_share=ratio(fp,FP),fn_share=ratio(fn,FN),fpr=ratio(fp,a-gt),fnr=ratio(fn,gt),
            photo_fpr=mean51([r['fp']/(r['area']-r['gt']) for r in blocks if r['area']>r['gt']]),
            photo_fnr=mean51([r['fn']/r['gt'] for r in blocks if r['gt']]),
            gt_photos=sum(1 for r in blocks if r['gt']),fp_photos=sum(1 for r in blocks if r['fp']))
    return out
def summarize51(rr,ls,ps):
    obj=objects_summary(ls)
    result=dict(n=len(rr),objects=obj,zones=byzone51(rr,'aligned'),native=byzone51(rr,'native'),classes={},sizes={},locations={})
    for k in TYPES if ls else []:
        subset=[z for z in ls if z['kind']==k]
        rows=[r['bytype'][k] for r in rr if r['bytype'][k]['gt']]
        m=result['classes'][k]=objects_summary(subset)
        m['fn_aligned']=total(rows,'fn')
        m['macro_aligned']=mean51([r['fn']/r['gt'] for r in rows])
        m['aligned_n']=len(rows)
        m['zones']={}
        for p in PARTS+EXTRA:
            counts=[r['typezones'][k][p] for r in rr]
            a,b=np.array(counts).sum(0).tolist()
            m['zones'][p]=dict(gt=a,fn=b,fnr=ratio(b,a))
        m['sizes']={p:objects_summary([z for z in subset if z['scale']==p]) for p in BINS}
    result['sizes']={k:objects_summary([z for z in ls if z['scale']==k]) for k in BINS}
    result['locations']={k:objects_summary([z for z in ls if z['zone']==k]) for k in PARTS}
    result['predicted']=dict(all=objects_summary(ps),sizes={k:objects_summary([z for z in ps if z['scale']==k]) for k in BINS},
          locations={k:objects_summary([z for z in ps if z['zone']==k]) for k in PARTS})
    for tag in ['fp','fn']:
        items=[r for r in rr if r['native']['all'][tag]>0]
        result[tag+'_whole_share']=mean51([r[tag+'_whole']/r['native']['all'][tag] for r in items])
        result[tag+'_whole_pooled']=ratio(total(rr,tag+'_whole'),result['native']['all'][tag])
    return result
def report51():
    rr,ls,ps=[get(R51/(k+'.json')) for k in ['photos','lesions','predictions']]
    summary={g:summarize51(*[subset51(bank,g) for bank in [rr,ls,ps]]) for g in COHORTS}
    save(R51/'summary.json',summary)
    write51('zone_summary.csv',[dict(group=g,grid=mode,zone=k,**v) for g,s in summary.items() for mode in ['zones','native'] for k,v in s[mode].items()])
    write51('class_summary.csv',[dict(group=g,kind=k,scale=p,**{m:x for m,x in t.items() if not isinstance(x,dict)}) for g,s in summary.items()
         for k,v in s['classes'].items() for p,t in [('all',v),*v['sizes'].items()]])
    for g,s in summary.items():
        print(g,s['objects']['n'],s['objects']['missed'],s['fp_whole_share'],s['fn_whole_share'])
        print([(k,v['n'],v['missed'],round(v['miss'],3),round(v['macro_aligned'],3)) for k,v in s['classes'].items()])
        if g in ['DDR','round_holdout']:
            for k,t in s['zones'].items():print(k,*[round((t[m] or 0)*100,2) for m in ['area_share','fp_share','fpr','target_share','fn_share','fnr']])
if __name__=='__main__':report51()
