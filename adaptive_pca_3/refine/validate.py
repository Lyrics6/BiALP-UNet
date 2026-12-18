"""Check the controls and four raw-image masks, and export visual comparisons."""
from run_image import configuration,maps
from compare import *
from collections import Counter
from separate import ratios as alternative,EXTRA
def gallery(results,methods):
    init_scoring()
    import compare
    dd=compare.dd
    records={r['image_id']:r for r in jobs()}
    def delta(r,k,metric):
        return r['main'][k][metric]-r['main']['base'][metric]
    dev=[r for r in results if r['role']=='lesion_dev']
    picked=[]
    for branch,metric,label in [('large','large_recall','大病灶召回改善最多'),('dark','MA_recall','微动脉瘤召回改善最多'),
                                ('dark','HE_recall','出血召回改善最多'),('both','dice','合用后 Dice 改善最多'),('both','dice','合用后 Dice 下降最多')]:
        pool=[r for r in dev if metric in r['main'][branch]]
        pick=min if '下降' in label else max
        row=pick(pool,key=lambda r:delta(r,branch,metric))
        id=row['id']
        r=records[id]
        a=fetch(r)
        f=a['fov']
        masks,_=ex.truth(dd[id],a['matrix'],f)
        y=np.logical_or.reduce(list(masks.values()))
        data,c=get_input(r)
        thumb=HERE/'gallery'/id
        thumb.mkdir(exist_ok=True,parents=True)
        yy,xx=np.nonzero(f)
        region=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        Image.fromarray(c['rgb'][region]).save(thumb/'input.png')
        for k,v in alternative(a,methods,get(EXTRA/'selection.json')['cut']).items():
            pred=full(v>1,f)
            assert int((pred&y).sum())==row['main'][k]['tp']
            overlay=np.uint8(c['rgb']*.46)
            overlay[y&~pred]=[40,233,215]
            overlay[pred&~y]=[255,116,51]
            overlay[y&pred]=[255,255,255]
            Image.fromarray(overlay[region]).save(thumb/(k+'.png'))
        picked.append(dict(id=id,label=label,metric=metric,values={k:row['main'][k][metric] for k in ARMS4}))
    save(HERE/'gallery/list.json',picked)
def main():
    threadpool_limits(1)
    methods=configuration()
    rows=get(SCORES/'per_photo.json')
    assert len(rows)==len(set(r['id'] for r in rows))==152
    roles=Counter(r['role'] for r in rows)
    assert roles==dict(lesion_dev=80,lesion_confirm=40,round_holdout=32)
    assert not set(get(HERE/'thresholds.json')['calibration'])&set(r['id'] for r in rows)
    large=methods['large']['weights'][0]
    dark=methods['dark']['weights'][1]
    assert methods['both']['weights']==[large,dark] and methods['base']['cut']==1
    assert sha(HERE/'compare.py')==get(HERE/'evaluation.json')['scorer']
    for path,h in get(OUT/'verification.json')['receipts'].items():assert sha(OUT/path)==h
    parity=[]
    for r in cases():
        stamp=get(HERE/'cache'/r['image_id']/'stamp.json')
        assert stamp['source']==r['sha256'] and stamp['sha']==sha(HERE/'cache'/r['image_id']/'data.npz')
        parity.append(stamp['parity'])
    assert max(parity)<.0001
    for key in ['DDR','lesion_dev','lesion_confirm','round_holdout']:
        old=get(OUT/'results/summary.json')[key]['stats']['detail']
        new=get(SCORES/'summary.json')['main'][key]['stats']['base']
        for k in set(old)&set(new):assert abs(old[k]-new[k])<1.e-8,(key,k)
    demo=HERE/'final081'
    r=next(r for r in cases() if r['image_id']=='teacher_081')
    data=fetch(r)
    info=get(demo/'summary.json')
    assert info['input_sha256']==r['sha256'] and info['archive']==sha(demo/'analysis.npz')
    with np.load(demo/'analysis.npz') as z:
        assert np.array_equal(z['matrix'],data['matrix'])
        for k,v in maps(data,methods).items():
            assert np.allclose(v,z[k][data['fov']],atol=1e-6,rtol=0)
            assert np.array_equal(z[k+'_mask'][data['fov']],combine(data,*methods[k]['weights'])>methods[k]['cut'])
        for key,v in alternative(data,methods,get(EXTRA/'selection.json')['cut']).items():
            if key in ['both','dark']:
                assert np.allclose(v,z['separate_'+key][data['fov']],atol=1e-6,rtol=0)
                assert np.array_equal(v>1,z['separate_'+key+'_mask'][data['fov']])
    extra=get(EXTRA/'per_photo.json')
    assert [r['id'] for r in extra]==[r['image_id'] for r in jobs() if r['role']!='normal_calibration']
    lookup={r['id']:r for r in rows}
    for r in extra:
        for k in ['base','large']:
            for field,value in r['main'][k].items():
                if field!='ap':assert value==lookup[r['id']]['main'][k][field]
    gallery(extra,methods)
    save(HERE/'verification.json',dict(roles=roles,max_baseline_change=max(parity),inputs=len(parity),
        original_results_preserved=True,smoke081_masks=6,checksums={p:sha(HERE/p) for p in ['detector.py','compare.py',
         'separate.py','separate/selection.json','separate/summary.json','separate/per_photo.csv','final081/summary.json',
         'run_image.py','selection.json','results/summary.json','results/per_photo.csv','gallery/list.json']}))
    print('Verified',roles,'maximum difference',max(parity))
if __name__=='__main__':main()
