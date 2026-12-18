"""Measure newly covered native pixels of the same 854 tiny MA components as in 4.3."""
from score44 import *
def raw44(r):
    rid=r['image_id']
    row=r if r['role']=='fresh' else fx.prior.dd[rid]
    a=field44(rid)
    with Image.open(row['annotations']['MA']) as im:
        mask=np.asarray(im.convert('L'))>0
        shape=im.size
    assert list(shape)==get(D44/'cache'/rid/'info.json')['shape']
    f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(shape,Image.Transform.AFFINE,
          tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    tiny=2*np.sqrt(stats[:,4]/np.pi)*960/max(shape)<=3
    loc=np.nonzero(f&mask&tiny[labels])
    return loc,labels[loc],shape
def inspect44(r,cfg,prior):
    rid=r['image_id']
    loc,objects,shape=raw44(r)
    size=np.bincount(objects)
    valid=size>0
    assert int(valid.sum())==prior[rid]['n'] and prior[rid]['stats']['ABC']['calibrated']['any_hit']==0
    arms=maps44(rid)
    near=cv2.dilate(arms['ring'],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    arms['support']=np.float32(near>=.2)
    scores={k:cv2.resize(z,shape,interpolation=cv2.INTER_LINEAR)[loc] for k,z in arms.items()}
    rec=dict(id=rid,role=r['role'],n=int(valid.sum()),pixels=len(objects))
    for mode in MODES44:
        out=rec[mode]={}
        for k,z in scores.items():
            cut=.5 if k=='support' else cfg['cuts'][mode][k]
            counts=np.bincount(objects[z>cut],minlength=len(size))
            out[k]=dict(any_hit=int((counts>0).sum()),covered25=int((counts[valid]>=size[valid]*.25).sum()),pixels=int(counts.sum()))
    return rec
def micro44():
    fx.prior.init()
    cfg=get(R44/'selection.json')
    prior={r['id']:r for r in get(RESULT/'micro_per_photo.json')}
    rows=[r for r in sets44()[1] if r['image_id'] in prior]
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(lambda r:inspect44(r,cfg,prior),rows))
    assert len(data)==len(prior) and sum(r['n'] for r in data)==854
    save(R44/'micro_per_photo.json',data)
    summary={}
    for role in ['fresh','lesion_confirm','both']:
        rr=[r for r in data if r['role']==role or role=='both']
        s=summary[role]=dict(n=sum(r['n'] for r in rr),photos=len(rr),pixels=sum(r['pixels'] for r in rr))
        for mode in MODES44:
            s[mode]={}
            for k in ARMS44+['support']:
                stats=s[mode][k]={m:sum(r[mode][k][m] for r in rr) for m in ['any_hit','covered25','pixels']}
                stats['photos']=sum(r[mode][k]['any_hit']>0 for r in rr)
            if role=='both':print(mode,s[mode])
    save(R44/'micro.json',summary)
if __name__=='__main__':micro44()
