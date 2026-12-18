from limit54 import *
def audit():
    check54()
    cfg=get(RES54/'limit_selection.json')
    assert cfg['code']==sha(D54/'limit54.py')
    cases={r['id']:r for r in get(RES54/'limit_photos.json')}
    before={r['id']:r for r in get(RES54/'photos.json')}
    cap=cfg['selection']['cap']
    normal=[]
    for rid,r in cases.items():
        assert r['added_fraction']<=cap
        for g in GRIDS:
            original=before[rid][g]['AC']
            x=r[g]
            assert x['tp']==original['tp']+x['new_tp'] and x['fp']==original['fp']+x['new_fp']
        if r['role']=='round_holdout':normal.append(r['native']['components'])
    root=D54/'limit_smoke'
    single=get(root/'summary.json')
    rid=get(D54/'verification.json')['smoke']
    assert single['source']==get(D54/'smoke'/'summary.json')['source']
    count=0
    for fp in (D54/'smoke').glob('*.png'):
        assert sha(fp)==sha(root/fp.name)
        count+=1
    assert single['limit_level']==cases[rid]['level']
    for g in GRIDS:
        img=np.asarray(Image.open(root/('limit_'+g+'.png')))>0
        idx,m=read54({'image_id':rid},g)
        mask=np.zeros_like(img)
        mask.ravel()[idx[m[LEVELS[single['limit_level']]]]]=True
        assert np.array_equal(mask,img)
    # Explicitly check native choices and masks on the two tightened photos as well.
    changed=[]
    for r in cases.values():
        if r['level']==2:continue
        rid=r['id']
        shape=np.load(C52/rid/'ed.npy',mmap_mode='r').shape
        idx,m=read54({'image_id':rid},'native')
        assert choose_limit54(sizes54(m,field_area54({'image_id':rid})),cap)==r['level']
        assert int(m[LEVELS[r['level']]].sum())==r['native']['tp']+r['native']['fp']
        changed.append(rid)
    result=dict(source=sha(RES54/'limit_selection.json'),reviewed=len(cases),changed=changed,primary_images_matched=count,
        limit_masks_matched=2,AC_preserved=True,normal_regions_after=sum(normal),total_normal_added=sum(r['native']['new_fp'] for r in cases.values() if r['role']=='round_holdout'))
    print(result)
    save(D54/'limit_verification.json',result)
if __name__=='__main__':audit()
