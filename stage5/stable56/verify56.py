"""Export predictions and independently verify both grids, controls and annotation counts."""
from freeze56 import *
def verify56():
    stable,cfg=stable56()
    assert stable['main']=='balanced_ML'
    fx.prior.init()
    rows=get(R55/'photos.json')
    ref={r['id']:r for r in rows}
    objects=get(R55/'lesions.json')
    for r in objects:
        assert r['base']<=r['balanced_L']<=r[stable['main']]<=r['size']
    cases=cases51()
    assert len(set(r['sha256'] for r in cases)|set(r['sig']['source'] for r in get(D55/'train.json'))|set(r['sha256'] for r in ordered45()[:80]))==495
    smoke=D56/'smoke'
    metadata=get(smoke/'summary.json')
    sample=next(r['image_id'] for r in cases if r['sha256']==metadata['source'])
    assert metadata['stable_digest']==sha(D56/'stable.json')
    for g in GRIDS:(D56/'masks'/g).mkdir(exist_ok=True,parents=True)
    def one(r):
        rid=r['image_id'];details=dict(id=rid,role=r['role'])
        diffs={}
        for g in GRIDS:
            t,y,labels,f,base=data55(r,g)
            signals=picks55(cfg,stable['mode'],t['z'])
            def extra(name):
                v=np.zeros_like(base)
                v.ravel()[t['idx'][signals[name]]]=1
                return v
            m,l=extra('M'),extra('L')
            final=base|m|l
            assert not (final&~f).any() and not (base&~final).any()
            for key,pred in [('base',base),('balanced_L',base|l),('balanced_ML',final)]:
                row=ref[rid][g][key]
                assert int(pred[y].sum())==row['tp'] and int(pred.sum())-row['tp']==row['fp']
                if 'components' in row:assert components45(pred)==row['components']
            dest=D56/'masks'/g/(rid+'.png')
            Image.fromarray(np.uint8(final)*255).save(dest,compress_level=2)
            with Image.open(dest) as im:assert np.array_equal(np.asarray(im)>0,final)
            details[g+'_sha256']=sha(dest)
            if rid==sample:
                tests=dict(limit=base,stable=final,balanced_ML=final,balanced_L=base|l,added_M=m,added_L=l)
                ix,controls=read54(r,g)
                for key in HIGH:
                    tests[key]=np.zeros_like(base);tests[key].ravel()[ix[controls[key]]]=True
                for key,q in tests.items():
                    with Image.open(smoke/(key+'_'+g+'.png')) as im:
                        diffs[key+'_'+g]=int(((np.asarray(im)>0)^q).sum())
        return details,diffs
    manifest=[];differences={}
    with ThreadPoolExecutor(2) as pool:
        for i,(detail,diff) in enumerate(pool.map(one,cases),1):
            manifest.append(detail);differences.update(diff)
            if i%30==0:print(i)
    assert len(manifest)==116 and len(objects)==3410 and len(differences)==18
    print(differences)
    assert not any(differences.values())
    write_output56('masks.csv',manifest)
    write_output56('per_image.csv',[dict(id=r['id'],group=r['role'],grid=g,method=k,**r[g][k]) for r in rows for g in GRIDS for k in ['base','balanced_L',stable['main']]])
    write_output56('per_lesion.csv',[{k:r[k] for k in ('id','role','kind','index','size','scale','base','balanced_L','balanced_ML')} for r in objects])
    save(D56/'verification.json',dict(selection=sha(D56/'stable.json'),entry=sha(D56/'run_image.py'),training=299,development=80,review=116,
        unique_source_hashes=495,annotated_components=3410,smoke=sample,single_photo_different_pixels=differences,mask_count=232,
        masks=sha(D56/'masks.csv'),baseline_preserved=True,per_image=sha(D56/'per_image.csv'),per_lesion=sha(D56/'per_lesion.csv')))
def write_output56(name,data):
    with (D56/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader();w.writerows(data)
if __name__=='__main__':verify56()
