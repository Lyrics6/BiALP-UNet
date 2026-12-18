"""Control for the extra area by lowering only the frozen 4.3 threshold on dev."""
from score44 import *
def main():
    cfg=get(R44/'selection.json')
    key=cfg['primary']
    records=get(R44/'per_photo.json')
    ref={r['id']:r for r in records}
    def score(rid):
        with np.load(T/'maps'/rid/'late.npz') as z:return z['ABC']
    fx.prior.init()
    test=sets44()[1]
    dev=[r for r in test if r['role']=='lesion_dev']
    assert [r['image_id'] for r in dev]==cfg['dev']
    target=np.mean([ref[r['image_id']]['matched'][key]['field_fpr'] for r in dev])
    grid=np.arange(0,6751,dtype='f')/10000
    def curve(r):
        rid=r['image_id']
        y,_=fx.prior.truth(r,field44(rid))
        neg=np.sort(score(rid)[~y])
        return 1-np.searchsorted(neg,grid,side='right')/len(neg)
    with ThreadPoolExecutor(3) as pool:rates=np.mean(list(pool.map(curve,dev)),0)
    i=int(np.argmin(abs(rates-target)))
    cut=i/10000
    lock(R44/'control_cut.json',dict(cut=cut,target=float(target),actual=float(rates[i]),dev=cfg['dev']))
    def measure(r):
        rid=r['image_id']
        y,labels=fx.prior.truth(r,field44(rid))
        return dict(id=rid,role=r['role'],annotated=int(y.sum()),pixels=len(y),stats=dict(base=fx.measure(y,labels,score(rid)>cut)))
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(measure,test))
    summary={}
    for role in ROLES44:
        rr=[r for r in rows if r['role']==role]
        z=summary[role]=fx.group(rr,['base'])['stats']['base']
        if role!='round_holdout':
            z['difference']=paired([ref[r['id']]['matched'][key]['dice']-r['stats']['base']['dice'] for r in rr])
        print(role,cut,z)
    prior=get(RESULT/'micro_per_photo.json')
    net=model('cuda')
    torch.set_num_threads(1)
    cases={r['image_id']:r for r in test}
    from tiny44 import raw44
    hits=covers=0
    for item in prior:
        if item['stats']['ABC']['peak']<=cut:continue
        r=cases[item['id']]
        loc,objects,shape=raw44(r)
        a,info,_,ctx,s=readcase(r)
        pred,_=combine(ctx,s,estimate(net,ctx,s,'cuda'))
        w,h,l,b=info
        z=cv2.resize(pred['ABC'][b:b+h,l:l+w],shape,interpolation=cv2.INTER_LINEAR)[loc]
        size=np.bincount(objects)
        cnt=np.bincount(objects[z>cut],minlength=len(size))
        hits+=int((cnt>0).sum())
        covers+=int(((size>0)&(cnt>=size*.25)).sum())
    print('tiny',hits,covers)
    save(R44/'control.json',dict(cut=cut,summary=summary,any_hit=hits,covered25=covers,rows=rows))
if __name__=='__main__':main()
