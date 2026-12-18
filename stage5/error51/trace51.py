"""Audit overlaps with old positive masks without assigning causal blame to a branch."""
from summary51 import *
def one51(r):
    rid=r['image_id']
    a,y,_,refs,z=read45(r)
    f=a['fov']
    fv=fb.sg.dt.FV[f]
    zones=zones45(rid)
    ed=z[KEYS45.index('ED')]>804
    _,dark,e=frozen45(rid)
    overlap=(e>.675).astype('uint8')+np.uint8(dark>.518)*2
    masks=dict(all=f[f],central=fv<15,macula=fv<45,repair=zones['repair'],rim=zones['rim'])
    out={}
    for k,m in masks.items():
        op={}
        for err,ix in [('fp',m&ed&~y),('fn',m&~ed&y)]:
            op[err]=dict(zip(['neither','E','D','both'],np.bincount(overlap[ix],minlength=4).tolist()))
        op['old_fp']=int((m&refs['standard']&~y).sum())
        op['true']=int((m&ed&y).sum())
        out[k]=op
    return dict(id=rid,role=r['role'],zones=out)
if __name__=='__main__':
    fx.prior.init()
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(one51,cases51()))
    groups={}
    for g in COHORTS:
        out=groups[g]={}
        rr=subset51(rows,g)
        for k in rows[0]['zones']:
            items=[r['zones'][k] for r in rr]
            op=out[k]={m:total(items,m) for m in ['old_fp','true']}
            for metric in ['fp','fn']:
                counts=op[metric]={b:sum(q[metric][b] for q in items) for b in ['neither','E','D','both']}
                if k=='all':assert sum(counts.values())==get(R51/'summary.json')[g]['zones']['all'][metric]
        if g in ['DDR','round_holdout']:print(g,out['central'],out['macula'],out['all'])
    save(R51/'trace.json',dict(groups=groups,rows=rows))
