"""Revisit the exact native microaneurysm components from stages 4.1 and 4.2."""
from measure43 import *
def run():
    protocol()
    fx.prior.init()
    torch.set_num_threads(1)
    net=model('cuda')
    small={z['id']:z for z in get(FB/'results/tiny_per_photo.json')}
    cuts=get(RESULT/'selection.json')['cuts']
    records=[]
    for r in fx.old.cohorts():
        rid=r['image_id']
        if rid not in small:continue
        a,info,shape,ctx,s=readcase(r)
        pred,_=combine(ctx,s,estimate(net,ctx,s,'cuda'))
        row=r if r['role']=='fresh' else fx.prior.dd[rid]
        with Image.open(row['annotations']['MA']) as im:mask=np.asarray(im.convert('L'))>0
        f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(shape,Image.Transform.AFFINE,
          tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
        tiny=2*np.sqrt(stats[:,4]/np.pi)*960/max(shape)<=3
        loc=np.nonzero(f&mask&tiny[labels])
        objects=labels[loc]
        size=np.bincount(objects,minlength=n)
        valid=size>0
        assert int(valid.sum())==small[rid]['n'] and len(objects)==small[rid]['pixels']
        image=dict(id=rid,role=r['role'],n=int(valid.sum()),stats={})
        for k,rawmap in pred.items():
            w,h,l,b=info
            v=cv2.resize(rawmap[b:b+h,l:l+w],shape,interpolation=cv2.INTER_LINEAR)[loc]
            modes={}
            for mode in MODES:
                counts=np.bincount(objects[v>cuts[mode][k]],minlength=n)
                modes[mode]=dict(any_hit=int((counts>0).sum()),covered25=int((counts[valid]>=size[valid]*.25).sum()))
            image['stats'][k]=dict(peak=float(v.max()),**modes)
        assert image['stats']['base']['fixed']['any_hit']==image['stats']['feedback']['fixed']['any_hit']==0
        records.append(image)
    sums={}
    for role in ['fresh','lesion_confirm']:
        rr=[r for r in records if r['role']==role]
        sums[role]=dict(n=sum(r['n'] for r in rr),stats={})
        for k in METHODS:
            v=[r['stats'][k] for r in rr]
            totals={mode:{m:sum(z[mode][m] for z in v) for m in ['any_hit','covered25']} for mode in MODES}
            sums[role]['stats'][k]=dict(peak=max(z['peak'] for z in v),**totals)
        print(role,sums[role]['n'],[(k,s['fixed']['any_hit'],s['calibrated']['any_hit']) for k,s in sums[role]['stats'].items()])
    assert sum(s['n'] for s in sums.values())==854
    save(RESULT/'micro_per_photo.json',records)
    save(RESULT/'micro.json',sums)
if __name__=='__main__':run()
