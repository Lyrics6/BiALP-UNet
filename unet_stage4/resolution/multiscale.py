"""Secondary control. Equal average of all resolutions within each inference method."""
from metrics41 import *
OUT=HERE/'multiscale'
def mixed(v):
    return {'mean'+m:(v['960'+m]+v['1536'+m]+v['1920'+m])/3 for m in 'FW'}
def protocol():
    lock(OUT/'design.json',dict(code=sha(__file__),primary=sha(HERE/'protocol.json'),
      reason='After first two resolutions. Test equal-weight multi-scale scores as an exploratory control. No new weights.',
      keys=['meanF','meanW'],rule='Mean of 960/1536/1920 in aligned coordinates. Threshold from prior 80 using same Dice grid, compare to 960F.'))
def run():
    protocol()
    fx.prior.init()
    rows=fx.old.cohorts()
    dev=[r for r in rows if r['role']=='lesion_dev']
    assert len(dev)==80
    curves=[]
    for r in dev:
        a,v,_=read(r,KEYS)
        y,_=fx.prior.truth(r,a)
        curves.append([fx.prior.curve(t,y) for t in mixed(v).values()])
    avg=np.mean(curves,axis=0)
    keys=['meanF','meanW']
    cuts={k:fx.GRID[s.argmax()] for k,s in zip(keys,avg)}
    lock(OUT/'selection.json',dict(cut=cuts,scores=avg.tolist(),design=sha(OUT/'design.json')))
    result=[]
    for r in rows:
        a,v,_=read(r,KEYS)
        y,labels=fx.prior.truth(r,a)
        s={k:fx.measure(y,labels,t>cuts[k]) for k,t in mixed(v).items()}
        s['base']=fx.measure(y,labels,v['960F']>.7)
        result.append(dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),stats=s))
    lock(OUT/'per_photo.json',result)
    out={}
    for role in ['fresh','lesion_confirm','lesion_dev','round_holdout']:
        g=[r for r in result if r['role']==role]
        out[role]=fx.group(g,keys+['base'])
        for k in keys:
            s=out[role]['stats'][k]
            if role!='round_holdout':
                s['vs_base']=paired([r['stats'][k]['dice']-r['stats']['base']['dice'] for r in g])
            print(role,k,cuts[k],s.get('dice'),s.get('misses'),s['field_fpr'])
    lock(OUT/'summary.json',out)
if __name__=='__main__':
    if 'plan' in sys.argv:protocol()
    else:run()
