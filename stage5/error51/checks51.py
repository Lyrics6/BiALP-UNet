"""Check sensitivity to radius and influence of extreme photos. No threshold changes."""
from summary51 import *
def sensitivity51(r):
    a,y,labels,_,s=read45(r)
    f=a['fov']
    rid=r['image_id']
    z=zones45(rid)
    v=s[KEYS45.index('ED')]>804
    fv=fb.sg.dt.FV[f]
    dist=fb.sg.dt.border(f)[f]
    assert np.array_equal(dist<12,z['rim'])
    regions={'mac'+str(q):fv<q for q in [15,25,35,45,60]}
    regions.update({'edge'+str(q):dist<q for q in [12,24,36,48,60]})
    records={}
    for k,m in regions.items():
        data=records[k]=counts51(y,v,m)
        if labels:
            data.update(he_gt=int((m&labels['HE']).sum()),he_fn=int((m&labels['HE']&~v).sum()))
    return dict(id=rid,role=r['role'],zones=records)
def check51():
    config51()
    fx.prior.init()
    s=get(R51/'summary.json')
    p=get(R51/'photos.json')
    l=get(R51/'lesions.json')
    pred=get(R51/'predictions.json')
    atlas=get(R51/'atlas.json')
    old=get(R45/'summary.json')
    for group in COHORTS:
        data=s[group]
        assert len(subset51(p,group))==data['n']
        assert data['objects']['n']==sum(data['sizes'][k]['n'] for k in BINS)==sum(v['n'] for v in data['classes'].values())
        for k,v in data['classes'].items():
            assert v['missed']<=v['under25']<=v['n']
            assert v['n']==sum(q['n'] for q in v['sizes'].values())
            if group!='DDR':assert abs(v['macro_aligned']+old[group]['stats']['ED'][k+'_recall']-1)<1e-8
        assert data['predicted']['all']['n']==sum(q['n'] for q in data['predicted']['locations'].values())
        assert sum(r['aligned']['all']['fp'] for r in subset51(p,group))==data['zones']['all']['fp']
    assert len(p)==116 and len(l)==3410 and len(pred)==3932
    assert s['DDR']['classes']['MA']['sizes']['tiny']['n']==854
    assert s['round_holdout']['predicted']['all']['n']==865
    for k,g in [('normal_fp','round_holdout'),('ddr_fp','DDR'),('ddr_fn','DDR')]:
        assert atlas[k]['count']==s[g]['zones']['all'][k[-2:]]
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(sensitivity51,cases51()))
    ddr=subset51(p,'DDR')
    he=sorted(ddr,key=lambda z:-z['bytype']['HE']['fn'])
    worst=[z['id'] for z in he[:2]]
    out=dict(top_he=worst,groups={})
    for g in COHORTS+['without2']:
        rr=subset51(rows,g) if g!='without2' else [z for z in subset51(rows,'DDR') if z['id'] not in worst]
        photos=[z for z in p if z['id'] in {r['id'] for r in rr}]
        zones=byzone51(photos,'aligned')
        den=zones['all']
        hefn=sum(r['bytype'].get('HE',{}).get('fn',0) for r in photos)
        obj=out['groups'][g]=dict(n=len(rr),fp=den['fp'],fn=den['fn'],he_fn=hefn,he_share=ratio(hefn,den['fn']),
            dim_fn=zones['dim']['fn'],regions={})
        for k in rows[0]['zones']:
            z=[r['zones'][k] for r in rr]
            agg={m:total(z,m) for m in z[0]}
            item=obj['regions'][k]=dict(**agg,area_share=agg['area']/den['area'],fp_share=ratio(agg['fp'],den['fp']),
                fp_photos=sum(e['fp']>0 for e in z),fn_share=ratio(agg['fn'],den['fn']),fnr=ratio(agg['fn'],agg['gt']),
                he_share=ratio(agg.get('he_fn',0),hefn))
        if g in ['DDR','round_holdout','without2']:
            print(g,hefn,obj['he_share'],[(k,*[round((v[m] or 0)*100,2) for m in ['area_share','fp_share','fn_share','fnr','he_share']],v['fp_photos']) for k,v in obj['regions'].items()])
    save(R51/'sensitivity.json',out)
    checks=dict(primary='ED',cut=804,selection=sha(R45/'selection.json'),source_summary=sha(R45/'summary.json'),
        normal=32,ddr=84,aligned_matches=len(p),micro_reference=854,native_normal_matches=32,lesions=len(l),predictions=len(pred),
        files={f.name:sha(f) for f in R51.iterdir() if f.suffix in ('.csv','.json')},
        code={f.name:sha(f) for f in D51.glob('*.py') if f.name!='report51.py'})
    save(D51/'verification.json',checks)
if __name__=='__main__':check51()
