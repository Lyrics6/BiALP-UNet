"""Recheck the exact tiny MA subset from 4.1. No threshold search on these examples."""
from scoring42 import *
def main(full):
    fx.prior.init()
    torch.set_num_threads(1)
    net=load(HERE/'second' if full else A)
    cases=fx.old.cohorts()
    old={z['id']:z for z in get(H/'resolution/results/ma_per_photo.json')}
    cuts=get(P/'selection.json')['cuts'] if full else None
    results=[]
    for r in cases:
        rid=r['image_id']
        if rid not in old or 'tiny' not in old[rid]['bins']:continue
        d=HERE/'context'/rid
        row=r if r['role']=='fresh' else fx.prior.dd[rid]
        with Image.open(r['image_path']) as im:
            shape=im.size
            x,info=features(np.array(im.convert('RGB')))
        with Image.open(row['annotations']['MA']) as im:mask=np.asarray(im.convert('L'))>0
        with np.load(H/'inference'/rid/'reference.npz') as ref:
            field=ref['fov'];matrix=ref['matrix']
        f=np.asarray(Image.fromarray(field.astype('uint8')).transform(shape,Image.Transform.AFFINE,tuple(matrix[:2].ravel()),resample=Image.Resampling.NEAREST))>0
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
        tiny=2*np.sqrt(stats[:,cv2.CC_STAT_AREA]/np.pi)*960/max(shape)<=3
        ix=np.nonzero(f&mask&tiny[labels])
        groups=labels[ix]
        sizes=np.bincount(groups,minlength=n)
        valid=sizes>0
        assert int(valid.sum())==old[rid]['bins']['tiny']['n'] and len(groups)==old[rid]['bins']['tiny']['pixels']
        rec=dict(id=rid,role=r['role'],n=int(valid.sum()),pixels=len(groups),stats={})
        if full:rec['stats']=get(HERE/'micro'/f'{rid}.json')['stats']
        for k in (['trained'] if full else KEYS):
            if k=='base':path=A/'context'/rid/'guided.npy'
            else:path=d/(('both' if k=='trained' else k)+'.npy')
            raw=images_to_scores(net,np.concatenate([x,np.load(path)],axis=2),'cuda')
            score=map_to_field(raw,info,shape,matrix,field)
            archive=A/'maps'/rid/'guided.npy' if k=='base' else HERE/'maps'/rid/(k+'.npy')
            assert np.array_equal(score,np.load(archive))
            w,h,l,b=info
            p=cv2.resize(raw[b:b+h,l:l+w],shape)[ix]
            counts=np.bincount(groups[p>.70],minlength=n)
            rec['stats'][k]=dict(peak=float(p.max()),hits=int(counts.sum()),any_hit=int((counts>0).sum()),covered25=int((counts[valid]>=.25*sizes[valid]).sum()))
        if not full:save(HERE/'micro'/f'{rid}.json',rec)
        results.append(rec)
        if len(results)%10==0:print('Tiny',len(results),flush=True)
    summary={}
    for role in ['fresh','lesion_confirm']:
        rr=[r for r in results if r['role']==role]
        summary[role]={k:dict(peak=max(r['stats'][k]['peak'] for r in rr),n=sum(r['n'] for r in rr),
            **{m:sum(r['stats'][k][m] for r in rr) for m in ['hits','any_hit','covered25']}) for k in (ALL if full else KEYS)}
        assert summary[role]['base']['hits']==0
        print(role,summary[role])
    folder=P if full else HERE/'frozen'
    save(folder/'tiny_summary.json',summary)
    save(folder/'tiny_per_photo.json',results)
if __name__=='__main__':main(sys.argv[1]=='full')
