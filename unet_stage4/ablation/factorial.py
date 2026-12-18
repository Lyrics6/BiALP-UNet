"""Predefined, separable switches. No tuning on either confirmation group."""
from learn import *
import infer as old
sys.path.insert(0,str(H))
import evaluate as prior
assert Path(prior.__file__).resolve()==H/'evaluate.py'
from collections import defaultdict
P=ROOT/'results'
ARMS=['base','A','B','C','AB','AC','BC','ABC']
EXTRA=['raw5','raw12','C_fixed','AB_check','ABC_check']
DARK=H.parent/'adaptive_pca_3/refine/separate/selection.json'
GRID=old.QGRID
BUDGET=.001
def register():
    old.trial_design()
    assert get(H/'selection.json')['weight']==.4 and get(H/'selection.json')['cutoffs']['fusion']==.475
    lock(ROOT/'design.json',dict(rules=sha(__file__),source=sha(H/'selection.json'),B=sha(DARK),
        training=sha(H/'fit_all.json'),modules={k:sha(ROOT/(k+'.py')) for k in ['centers','learn','maps','signals']},
        grid=GRID,A_budget=BUDGET,primary=ARMS,diagnostic=EXTRA,
        rule=['A adds specialist pixels. Maximize macro Dice of base OR A on previous 80 at <=0.001 added mean false-positive fraction on non-lesion pixels. Tie goes to higher threshold.',
              'B adds third-stage compact dark response at its existing cutoff. No retuning.',
              'C substitutes 12-channel U-Net in the same 40% PCA fusion. Macro Dice threshold on the same previous 80. Also compare fixed original cutoff and unfused networks.',
              'AB/AC/BC/ABC use unmodified switches. Additional AB_check and ABC_check require B candidates to have specialist support at least half the A threshold, while high A is unchanged.',
              'Report DDR validation 44, previous confirmation 40, development 80, previous 120 and normal RFMiD 32 separately. All previously reviewed.']))
def read_scores(r,guided=True):
    a=prior.inputs(r)
    rid=r['image_id']
    ctx=ROOT/'context'/rid
    meta=get(ctx/'stamp.json')
    assert meta['identity']==dict(source=r['sha256'],code=sha(ROOT/'signals.py'))
    assert sha(ctx/'dark.npy')==meta['dark']
    a['dark']=np.load(ctx/'dark.npy')
    d=ROOT/'maps'/rid
    for k in (['specialist','guided'] if guided else ['specialist']):
        s=get(d/(k+'.json'))
        assert s['value']==sha(d/(k+'.npy'))
        assert s['sig']['image']==r['sha256'] and s['sig']['code']==sha(ROOT/'maps.py')
        assert s['sig']['weights']==sha(ROOT/k/'net.pt')
        assert s['sig']['ref']==sha(H/'inference'/rid/'reference.npz')
        if k=='guided':assert s['sig']['extra']==meta['archive']
        a[k]=np.load(d/(k+'.npy'))
    return a
def choices(a,cfg):
    base=old.fusion(a['fit_all'],a['pca'],.4)>.475
    u=a['specialist']>cfg['A']
    b=a['dark']>cfg['B']
    result=dict(base=base,A=base|u,B=base|b,AB=base|u|b)
    check=u|(b&(a['specialist']>cfg['A']/2))
    result['AB_check']=base|check
    if 'guided' in a:
        x=old.fusion(a['guided'],a['pca'],.4)
        c=x>cfg['C']
        result.update(C=c,AC=c|u,BC=c|b,ABC=c|u|b,ABC_check=c|check,
            C_fixed=x>.475,raw5=a['fit_all']>.725,raw12=a['guided']>cfg['raw12'])
    return result
def development(r,guided):
    assert r['role']=='lesion_dev'
    a=read_scores(r,guided)
    y,_=prior.truth(r,a)
    assert y.any()
    if guided:return [prior.curve(old.fusion(a['guided'],a['pca'],.4),y),prior.curve(a['guided'],y)]
    base=old.fusion(a['fit_all'],a['pca'],.4)>.475
    score=a['specialist']
    def counts(mask):
        return int((mask&base).sum())+np.sum(score[mask&~base][:,None]>np.array(GRID,'f')[None,:],axis=0)
    tp=counts(y)
    fp=counts(~y)
    return [2*tp/(tp+fp+y.sum()),(fp-int(base[~y].sum()))/(~y).sum()]
def tune(guided=False):
    dev=[r for r in old.cohorts() if r['role']=='lesion_dev']
    assert len(dev)==80 and [r['image_id'] for r in dev]==get(H/'selection.json')['dev']
    mean=np.mean([development(r,guided) for r in dev],0)
    if not guided:
        ok=np.flatnonzero(mean[1]<=BUDGET)
        assert len(ok)
        j=max(ok,key=lambda i:(mean[0,i],i))
        cfg=dict(A=GRID[j],B=get(DARK)['cut'],design=sha(ROOT/'design.json'),specialist=sha(ROOT/'specialist/net.pt'),curves=mean.tolist())
        lock(ROOT/'early.json',cfg)
        print('A B',cfg['A'],cfg['B'],'dev dice, added FPR',mean[:,j],flush=True)
    else:
        cfg=get(ROOT/'early.json')
        cfg.update(C=GRID[int(mean[0].argmax())],raw12=GRID[int(mean[1].argmax())],guided=sha(ROOT/'guided/net.pt'),C_curves=mean.tolist())
        lock(ROOT/'selection.json',cfg)
        print('C raw12',cfg['C'],cfg['raw12'],'dev dice',mean.max(1),flush=True)
    return cfg
def config():
    cfg=get(ROOT/'selection.json')
    assert cfg['design']==sha(ROOT/'design.json') and sha(__file__)==get(ROOT/'design.json')['rules']
    for k,h in get(ROOT/'design.json')['modules'].items():assert h==sha(ROOT/(k+'.py'))
    for k in ['specialist','guided']:assert cfg[k]==sha(ROOT/k/'net.pt')
    assert sha(H/'selection.json')==get(ROOT/'design.json')['source']
    return cfg
def measure(y,labels,mask):
    tp=int(mask[y].sum())
    area=int(mask.sum())
    n=int(y.sum())
    stats=dict(tp=tp,fp=area-tp,fn=n-tp,field_fpr=(area-tp)/(len(y)-n))
    if n:
        stats.update(dice=2*tp/(area+n),precision=tp/max(1,area),recall=tp/n,zero_hit=int(tp==0))
        for k,x in labels.items():
            if x.any():stats[k+'_recall']=float(mask[x].mean())
    return stats
def assess(r,cfg,original,guided):
    a=read_scores(r,guided)
    y,labels=prior.truth(r,a)
    val=choices(a,cfg)
    scores={k:measure(y,labels,v) for k,v in val.items()}
    for k,v in scores['base'].items():assert v==original['stats']['fusion'][k],(r['image_id'],k)
    return dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),pixels=len(y),stats=scores)
def group(rows,keys):
    out={}
    for k in keys:
        measures=defaultdict(list)
        for r in rows:
            for m,v in r['stats'][k].items():measures[m].append(v)
        s={m:float(np.mean(v)) for m,v in measures.items()}
        if measures.get('zero_hit'):
            s['misses']=sum(measures['zero_hit'])
            for j in [0,1]:
                s['recovered' if j==0 else 'lost']=sum(r['stats']['base'].get('zero_hit')==1-j and r['stats'][k].get('zero_hit')==j for r in rows)
        out[k]=s
    return dict(n=len(rows),positive=sum(x['annotated']>0 for x in rows),counts={m:len(v) for m,v in measures.items()},stats=out)
def evaluate(guided):
    checks={r['id']:r for r in get(H/'results/per_photo.json')}
    rows=old.cohorts()
    train=get(H/'fit_all.json')['rows']
    assert len(train)==299 and len({r['sha256'] for r in train+rows})==495
    cfg=config() if guided else get(ROOT/'early.json')
    scores=[assess(r,cfg,checks[r['image_id']],guided) for r in rows]
    keys=ARMS+EXTRA if guided else ['base','A','B','AB','AB_check']
    result={}
    for role in ['lesion_dev','lesion_confirm','previous120','fresh','round_holdout']:
        rr=[r for r in scores if r['role']==role or (role=='previous120' and r['role'].startswith('lesion'))]
        summ=result[role]=group(rr,keys)
        print(role,summ['n'],summ['positive'])
        if role in ['fresh','round_holdout','lesion_confirm']:
            for k,s in summ['stats'].items():
                print(k,*[round(s[m],5) for m in ['dice','MA_recall','HE_recall','recall','precision','misses','field_fpr'] if m in s])
    dest=P if guided else ROOT/'early'
    lock(dest/'per_photo.json',scores)
    lock(dest/'summary.json',result)
if __name__=='__main__':
    prior.init()
    register()
    if sys.argv[1]=='early':
        tune()
        evaluate(False)
    elif sys.argv[1]=='all':
        tune(True)
        evaluate(True)
