"""Secondary analysis at a matched development negative-pixel fraction, no test-set targeting."""
from scoring42 import *
def main(full):
    fx.prior.init()
    items=fx.old.cohorts()
    keys=ALL if full else KEYS
    dest=P if full else HERE/'frozen'
    design=HERE/'matched_design.json'
    lock(design,dict(code=sha(__file__),reason='Exploratory control after frozen feedback increased false positives. Match 960F mean negative pixel rate on development 80. Resolution .001, tie goes to stricter cutoff.',target=.7))
    grid=np.arange(1,1000,dtype='f')/1000
    all_curves=[]
    for r in items:
        if r['role']!='lesion_dev':continue
        a,v,_=predictions(r,full)
        y,_=fx.prior.truth(r,a)
        def curve(x):
            t=np.sort(x[~y])
            return 1-np.searchsorted(t,grid,side='right')/len(t)
        all_curves.append([curve(v[k]) for k in keys])
    assert len(all_curves)==80
    means=np.mean(all_curves,axis=0)
    target=float(means[0,699])
    pick=[998-int(np.argmin(abs(t[::-1]-target))) for t in means]
    pick[0]=699
    cuts={k:(i+1)/1000 for k,i in zip(keys,pick)}
    achieved={k:float(means[j,i]) for j,(k,i) in enumerate(zip(keys,pick))}
    if full:assert {k:cuts[k] for k in KEYS}==get(HERE/'frozen/matched_cuts.json')['cuts']
    lock(dest/'matched_cuts.json',dict(cuts=cuts,target=target,achieved=achieved,design=sha(design)))
    print('Matched',cuts,achieved,flush=True)
    rows=[]
    for r in items:
        if r['role']=='lesion_dev':continue
        a,v,_=predictions(r,full)
        y,labels=fx.prior.truth(r,a)
        scores={k:fx.measure(y,labels,t>cuts[k]) for k,t in v.items()}
        rows.append(dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),stats=scores))
    out={}
    for role in ['fresh','lesion_confirm','round_holdout']:
        subset=[r for r in rows if r['role']==role]
        stats=out[role]=fx.group(subset,keys)
        for k,s in stats['stats'].items():
            metric='dice' if role!='round_holdout' else 'field_fpr'
            s['vs_base']=paired([r['stats'][k][metric]-r['stats']['base'][metric] for r in subset])
            print(role,k,*[round(s[m],6) for m in ['dice','recall','precision','misses','field_fpr'] if m in s])
    lock(dest/'matched_per_photo.json',rows)
    lock(dest/'matched.json',out)
if __name__=='__main__':main(sys.argv[1]=='full')
