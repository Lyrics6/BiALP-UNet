"""Same six synthetic perturbations as stage 3. No changes to upstream geometry or vessel repair."""
from feedback42 import *
import feedback42 as fb
from contrast import paired
OUT=HERE/'probe'
def one(r,net,device):
    assert r['role']=='round_holdout'
    rid=r['image_id']
    d=HERE/'context'/rid
    rec=get(d/'stamp.json')
    identity=dict(input=sha(d/'stamp.json'),design=sha(HERE/'design.json'),code=sha(__file__),image=r['sha256'])
    path=OUT/(rid+'.json')
    if path.exists():
        data=get(path)
        assert data['identity']==identity
        return data
    a,c,shape=fetch(r)
    f=a['fov']
    inj,labels,dots=sg.dt.inject(c,f,r['sha256'])
    with Image.open(r['image_path']) as im:image=np.array(im.convert('RGB'))
    # Apply matching raw-space disturbances. First-stage anatomy, color and quality are held fixed.
    for i,dot in enumerate(dots,1):
        mask=Image.fromarray(np.uint8(labels==i)).transform(shape,Image.Transform.AFFINE,tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST)
        ix=np.asarray(mask)>0
        assert ix.any()
        image[ix]=np.clip(image[ix].astype(int)+np.array([10,25,10])*dot['sign'],0,255)
    x,info=features(image)
    z=fb.pca.predict(a,inj)
    _,extra=encode(a,inj,z,shape)
    score=map_to_field(images_to_scores(net,np.concatenate([x,extra],2),device),info,shape,a['matrix'],f)
    results={}
    obs=inj['rgb'][:,:,1].astype('f')-c['rgb'][:,:,1]
    def measure(k,bg):
        assert sha(d/(k+'_green.npy'))==rec['files'][k+'_green.npy']
        delta=bg[:,:,1][f]-np.load(d/(k+'_green.npy'))
        item=results[k]={}
        for i,dot in enumerate(dots,1):
            core=labels[f]==i
            key=str(dot['radius'])+('_bright' if dot['sign']>0 else '_dark')
            item[key]=float((delta[core]*dot['sign']).sum()/abs(obs[f][core]).sum())
    measure('base',z['background'])
    for k,out in rebuild(a,inj,score,KEYS[1:],z['global_rgb']):measure(k,out['background'])
    data=dict(identity=identity,dots=dots,copied=results)
    save(path,data)
    return data
def main():
    freeze()
    init()
    net=load(A)
    results=[]
    start=time.monotonic()
    for r in fx.old.cohorts():
        if r['role']!='round_holdout':continue
        item=one(r,net,'cuda')
        results.append(item['copied'])
        print(len(results),round(time.monotonic()-start,1))
    assert len(results)==32
    summary={}
    for k in KEYS:
        summary[k]={}
        for size in results[0][k]:
            values=[r[k][size] for r in results]
            diffs=[r[k][size]-r['base'][size] for r in results]
            summary[k][size]=dict(mean=float(np.mean(values)),abs_mean=float(np.mean(np.abs(values))),paired=paired(diffs))
        print(k,{s:round(t['mean'],5) for s,t in summary[k].items()})
    lock(OUT/'summary.json',summary)
if __name__=='__main__':main()
