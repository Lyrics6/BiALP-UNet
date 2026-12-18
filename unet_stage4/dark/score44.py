"""Freeze thresholds using 80 development photos only. Never remove ABC predictions."""
from infer44 import *
BUDGETS={'tight':.0001,'matched':.0005,'wide':.0015}
MODES44=list(BUDGETS)+['dice']
ROLES44=['lesion_dev','lesion_confirm','fresh','round_holdout']
def read44(r):
    rid=r['image_id']
    d=D44/'cache'/rid
    rec=get(d/'pred.json')
    assert rec['sig']['code']==sha(D44/'infer44.py') and rec['archive']==sha(d/'field.npz')
    with np.load(d/'field.npz') as z:vals=dict(z)
    p=T/'maps'/rid
    assert get(p/'late.json')['archive']==sha(p/'late.npz')
    with np.load(p/'late.npz') as z:base=z['ABC']>.675
    a=field44(rid)
    y,labels=fx.prior.truth(r,a)
    return base,vals,y,labels
def choose44():
    dev=[r for r in sets44()[1] if r['role']=='lesion_dev']
    ids=[r['image_id'] for r in dev]
    assert ids==get(H/'selection.json')['dev'] and len(ids)==80
    assert get(RESULT/'selection.json')['cuts']['calibrated']['ABC']==.675
    grid=np.arange(0,1001,dtype='f')/1000
    def curve(r):
        base,vals,y,_=read44(r)
        def above(x):
            index=np.searchsorted(grid,x,side='left')
            return np.cumsum(np.bincount(index,minlength=len(grid)+1)[::-1])[::-1][1:]
        scores=[]
        for k in ARMS44:
            tp=above(vals[k][y&~base])
            fp=above(vals[k][~y&~base])
            dice=2*(base[y].sum()+tp)/(base.sum()+y.sum()+tp+fp)
            scores.append([dice,fp/(~y).sum()])
        return scores
    with ThreadPoolExecutor(3) as pool:mean=np.mean(list(pool.map(curve,dev)),0)
    cfg=dict(dev=ids,code=sha(__file__),inference=sha(D44/'infer44.py'),model=sha(MODEL44/'net.pt'),
             baseline=sha(RESULT/'selection.json'),budget=BUDGETS,cuts={},performance={})
    for mode in MODES44:
        cfg['cuts'][mode]={}
        cfg['performance'][mode]={}
        for k,(dice,neg) in zip(ARMS44,mean):
            j=int(np.flatnonzero(neg<=BUDGETS[mode])[0]) if mode in BUDGETS else 1000-int(np.argmax(dice[::-1]))
            cfg['cuts'][mode][k]=j/1000
            cfg['performance'][mode][k]=dict(dice=float(dice[j]),extra_fpr=float(neg[j]))
        print(mode,cfg['cuts'][mode],cfg['performance'][mode])
    cfg['primary']=max(ARMS44,key=lambda k:cfg['performance']['matched'][k]['dice'])
    lock(R44/'selection.json',cfg)
    return cfg
def one44(r,cfg,ref):
    base,vals,y,labels=read44(r)
    rid=r['image_id']
    d=FB/'context'/rid
    zones=dict(zip(get(d/'stamp.json')['zone_names'],np.load(d/'zones.npy')))
    def measure(v):
        s=previous.measure(y,labels,v,zones)
        for name in ['vessel','repair']:
            overlap=zones[name]&y
            if overlap.any():s[name+'_recall']=float(v[overlap].mean())
        return s
    orig=measure(base)
    assert orig==ref[rid]['calibrated']['ABC'],rid
    row=dict(id=rid,role=r['role'],annotated=int(y.sum()),pixels=len(y))
    for mode in MODES44:
        out=row[mode]=dict(base=orig)
        for k in ARMS44:
            out[k]=measure(base|(vals[k]>cfg['cuts'][mode][k]))
            assert out[k]['tp']>=orig['tp'] and out[k]['fp']>=orig['fp']
    return row
def summarize44(rows,mode):
    z=fx.group([dict(r,stats=r[mode]) for r in rows],['base']+ARMS44)
    z['paired']={}
    for k in ARMS44:
        z['paired'][k]={}
        for metric in ['dice','recall','precision','field_fpr','MA_recall','HE_recall','vessel_recall']:
            v=[r[mode][k][metric]-r[mode]['base'][metric] for r in rows if metric in r[mode]['base']]
            if v:z['paired'][k][metric]=paired(v)
        s=z['stats'][k]
        s['extra_tp']=sum(r[mode][k]['tp']-r[mode]['base']['tp'] for r in rows)
        s['extra_fp']=sum(r[mode][k]['fp']-r[mode]['base']['fp'] for r in rows)
        s['extra_precision']=s['extra_tp']/max(1,s['extra_tp']+s['extra_fp'])
    return z
def main44():
    fx.prior.init()
    cfg=choose44()
    ref={r['id']:r for r in get(RESULT/'per_photo.json')}
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(lambda r:one44(r,cfg,ref),sets44()[1]))
    save(R44/'per_photo.json',rows)
    summary={}
    for mode in MODES44:
        summary[mode]={}
        for role in ROLES44:
            z=summary[mode][role]=summarize44([r for r in rows if r['role']==role],mode)
            print(mode,role,[(k,*[round(s.get(m,0),5) for m in ['dice','MA_recall','field_fpr']]) for k,s in z['stats'].items()])
    save(R44/'summary.json',summary)
    data=[dict(id=r['id'],role=r['role'],mode=m,arm=k,**v) for r in rows for m in MODES44 for k,v in r[m].items()]
    with (R44/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader();writer.writerows(data)
if __name__=='__main__':main44()
