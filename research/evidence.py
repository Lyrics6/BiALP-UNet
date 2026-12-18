from eval_final import *
import shutil
def compare():
    data={}
    def table(path,filters,key='id'):
        rows=readcsv(path)
        result={r[key]:float(r['dice']) for r in rows if r.get('role') in ['lesion_confirm','fresh'] and all(r[k]==v for k,v in filters.items())}
        return result
    groups={r['id']:r['group'] for r in readcsv('stage5/stable56/per_image.csv') if r['group']!='round_holdout'}
    ids=[k for k,v in groups.items() if v=='lesion_confirm']
    assert len(ids)==40
    for k in ['plain','adjusted']:data[k]=table(P/'ordinary.csv',dict(method=k))
    for k in ['paper3','paper4','ML']:
        data[k]={r['id']:float(r['dice']) for r in readcsv(P/'references.csv') if r['region']=='full' and r['method']==k}
    for k in ['baseline','adaptive','detail']:data[k]=table('adaptive_pca_3/results/per_photo.csv',dict(method=k),'image_id')
    for k in ['raw5','raw12']:data[k]=table('unet_stage4/ablation/results/combined_per_photo.csv',dict(variant=k))
    for k in ['global','local','both','trained']:
        data[k]={r['id']:r['fixed'][k]['dice'] for r in get('unet_stage4/feedback/results/per_photo.json') if r['role'] in ['lesion_confirm','fresh']}
    data['gate']=table('unet_stage4/trust/results/per_photo.csv',dict(method='ABC',threshold_mode='calibrated'))
    data['soft']=table('unet_stage4/dark/results/per_photo.csv',dict(mode='matched',arm='soft'))
    data['ED']=table('unet_stage4/fusion45/results/per_photo.csv',dict(arm='ED'))
    for k in ['base','balanced_ML']:
        data[k]={r['id']:float(r['dice']) for r in readcsv('stage5/stable56/per_image.csv') if r['grid']=='aligned' and r['method']==k and r['id'] in groups}
    for r in readcsv(P/'ordinary.csv'):
        if r['role']=='lesion_confirm':assert int(r['gt'])==next(int(s['gt']) for s in readcsv('adaptive_pca_3/results/per_photo.csv') if s['image_id']==r['id'])
    rows=[]
    for k,d in data.items():
        assert set(ids)<=set(d)
        print(k,len(d),round(np.mean([d[i] for i in ids]),5))
        for i,v in d.items():rows.append(dict(id=i,group=groups[i],method=k,dice=v))
    put('ablation_photos.csv',rows)
    stats=[]
    for k,ref in [('plain',None),('adjusted','plain'),('baseline','plain'),('adaptive','baseline'),('detail','adaptive'),('paper3',None),('paper4',None),('raw5',None),('raw12','raw5'),('global','raw12'),('local','raw12'),('both','raw12'),('trained','raw12'),('gate','both'),('soft','gate'),('ED','soft'),('base','ED'),('balanced_ML','base')]:
        for n in [40,44,84]:
            subset=ids if n==40 else [i for i in groups if i not in ids] if n==44 else list(groups)
            if not set(subset)<=set(data[k]):continue
            y=np.array([data[k][i] for i in subset])
            row=dict(method=k,n=n,dice=y.mean(),reference=ref)
            if ref:
                delta=y-np.array([data[ref][i] for i in subset])
                row.update(change=delta.mean(),lower=ci(delta)[0],upper=ci(delta)[1],improved=int((delta>0).sum()))
            stats.append(row)
    put('ablation.csv',stats)
    summary=get('stage5/stable56/results.json')
    stages=[]
    for name in ['base','balanced']:
        s=get('stage5/filter52/results/summary.json')
        stages.append(dict(name='4.5 ED' if name=='base' else '5.2 balanced',dice=s['DDR']['stats'][name]['aligned']['dice'],normal=s['round_holdout']['stats'][name]['native']['field_fpr']))
    v=next(r for r in readcsv('stage5/bright53/results/comparison.csv') if r['mode']=='standard' and r['method']=='V')
    stages.append(dict(name='5.3 V',dice=v['dice84'],normal=v['normal_fraction']))
    for r in readcsv('stage5/tiny531/results/comparison.csv'):
        if r['mode']=='standard' and r['arm'] in ['AC','C','BC']:stages.append(dict(name='5.3.1 '+r['arm'],dice=r['dice'],normal=r['normal_fraction']))
    for k,s in summary.items():
        stages.append(dict(name='5.4 limit' if k=='base' else '5.5 '+k,dice=s['DDR']['aligned']['dice'],normal=s['round_holdout']['native']['field_fpr'],hits=s['DDR']['objects']['all']['hits']))
    put('stage5.csv',stages)
def audit():
    fit=prior('unet_stage4/fit_all')
    dev=[r for r in prior('lesion_region_fusion_20261213/manifest') if r['role']=='lesion_dev']
    base=[r for r in prior('lesion_extension/active_manifest_v2') if r['role'] in ['normal_fit','normal_calibration']]
    assert len(fit)==299 and len(dev)==80 and len(base)==188
    he=get('basic_v6/runtime/he_v6/split.json')
    pool={r['sha256'] for r in fit+dev+base+he['train']+he['validation']}
    for k in ['stage5/fusion55/train.json','stage5/tiny531/train.json','stage5/bright53/train.json']:
        assert {r['id'] for r in get(k)}=={r['image_id'] for r in fit}
    check=readcsv(P/'photos.csv')
    assert not {r['sha256'] for r in check}&pool
    rows=[]
    for case,d in [('081',H/'check_single/result')]+[(p.name[5:],p) for p in (H/'check_batch').glob('0*')]:
        ref=Path('stage5/stable56/example081') if case=='081' else H/'runs'/('DDR_'+case)
        for grid in ['native','aligned']:
            name='stable_'+grid+'.png'
            diff=int((load(d/name)!=load(ref/name)).sum())
            assert diff==0
            rows.append(dict(id=case,grid=grid,different=diff,mask_sha256=digest(d/name)))
    assert len(rows)==6
    put('smoke.csv',rows)
    for g,r in cases():
        name=r['image_id']
        if g=='review':continue
        folder=P/'predictions'/name
        folder.mkdir(exist_ok=True,parents=True)
        for k in ['stable_native.png','stable_aligned.png','summary.json','limit_native.png']:
            shutil.copyfile(H/'runs'/name/k,folder/k)
        if g=='normal':shutil.copyfile(H/'runs'/name/'field.png',folder/'field.png')
    print('sha screened',len(pool))
def examples():
    rows=readcsv(P/'photos.csv')
    selection=['DDR_20170525111826224','DDR_007-7023-400','seg_IDRiD_61','seg_IDRiD_59','DDR_007-7176-400','DDR_007-2848-100','blur_DDR_007-2848-100','normal_460']
    (P/'examples').mkdir(exist_ok=True)
    for group,r in cases():
        name=r['image_id']
        if name not in selection:continue
        path=Path('stage5/stable56/masks/native')/(name+'.png') if group=='review' else H/'runs'/name/'stable_native.png'
        m=load(path)
        y=truth(r,m.shape)[0] if group!='normal' else np.zeros_like(m)
        ix=y.astype('uint8')+2*m.astype('uint8')
        palette=[9,25,42,255,162,75,221,108,196,65,202,192]
        im=Image.fromarray(ix)
        im.putpalette(palette)
        im.save(P/'examples'/(name+'.png'),bits=2)
        assert np.array_equal(ix,np.array(Image.open(P/'examples'/(name+'.png'))))
if __name__=='__main__':
    compare();audit();examples()
