from inputs63 import *
from statistics import mean
import itertools
def spans(a):
    bounds=np.flatnonzero(np.diff(a.ravel().astype('i1'),prepend=0,append=0))
    assert np.diff(bounds.reshape(-1,2),axis=1).sum()==a.sum()
    return bounds.tolist()
def main():
    d=OUT/'policy'
    arms=['guard','recall','ABCD','controlled']
    vals={r['arm']:r for r in get(OUT/'metrics.json')}
    combos=[''.join(s) for n in range(5) for s in itertools.combinations('ABCD',n)]
    def name(a):return {'':'ctrl','A':'A+'}.get(a,a)
    effects=[]
    for a in 'ABCD':
        pairs=[(vals[name(s)],vals[name(''.join(sorted(a+s)))]) for s in combos if a not in s]
        assert len(pairs)==8
        effects.append(dict(factor=a,**{k:mean(r[k]-l[k] for l,r in pairs) for k in ['recall','precision','dice','all_hits','weak_hits','miss_25','touched','HE_cov','SE_cov']}))
    write(OUT/'effects.csv',effects)
    allrows=table(d/'photos.csv')
    folds=[]
    for a in ['base']+arms:
        for f in range(1,6):
            part=[r for r in allrows if r['arm']==a and int(r['fold'])==f]
            assert len(part)==12
            folds.append(dict(arm=a,fold=f,**{k:mean(float(r[k]) for r in part) for k in ['recall','precision','dice','fp_area']}))
    write(OUT/'folds.csv',folds)
    for a in arms:
        assert np.array_equal(mask_at(OUT/'demo406'/('stage63_'+a+'.png')),mask_at(d/a/'TJDR_train_406.png'))
    idx={(r['id'],r['kind'],r['index'],r['arm']):r for r in table(d/'blocks.csv')}
    photos=table(BASE/'lesions.csv')
    items=[]
    for p in table(TJ/'pairs60.csv'):
        key=p['id']
        with Image.open(p['annotation']) as im:gt=np.array(im)
        assert gt.shape[0]==gt.shape[1] and sha(p['image'])==p['sha256']
        old=mask_at(H/'masks/recall'/(key+'.png'))
        preds={a:mask_at(d/a/(key+'.png')) for a in arms}
        for r in photos:
            if r['id']!=key:continue
            x,y,w,h,area=[int(r[k]) for k in ['x','y','width','height','area']]
            k=r['kind']
            n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(gt[y:y+h,x:x+w]==(2 if k=='HE' else 4)),connectivity=8)
            j,=[j for j in range(1,n) if tuple(st[j])==(0,0,w,h,area)]
            side=min(len(gt),max(round(max(w,h)*1.65),round(len(gt)*.15)))
            l=max(0,min(x+(w-side)//2,len(gt)-side));t=max(0,min(y+(h-side)//2,len(gt)-side))
            sl=np.s_[t:t+side,l:l+side]
            m=np.zeros((side,side),bool)
            m[y-t:y+h-t,x-l:x+w-l]=z==j
            before=old[sl]&m
            obj=dict(id=key,index=r['index'],kind=k,side=side,x=l,y=t,size=len(gt),area=area,low=int(k=='HE' and int(r['low6'])),contrast=float(r['abs_green_diff']),old=int(before.sum()),mask=spans(m),tp=spans(before),new={})
            for a,pred in preds.items():
                row=idx[key,k,r['index'],a]
                hit=int(pred[sl][m].sum())
                assert int(row['hit'])==hit and int(row['before'])==obj['old']
                gain=pred[sl]&~old[sl]
                obj['new'][a]=dict(hit=hit,tp=spans(gain&m),fp=spans(gain&(gt[sl]==0)))
            items.append(obj)
    assert len(items)==100 and sum(not i['old'] for i in items)==16 and sum(i['low'] for i in items)==6
    items.sort(key=lambda b:(-b['low'],b['old']>0,b['id']))
    checks={r['arm']:r for r in table(OUT/'review_summary.csv')}
    summary={r['arm']:r for r in table(d/'summary.csv')}
    for a in ['base','ABCD','ABCD_open','strong']:
        for k in summary[a]:
            if k!='arm':assert abs(float(summary[a][k])-vals[a][k])<1e-8
    report=dict(rows=summary,checks=checks,items=items,folds=folds,effects=effects,full=[vals[name(a)] for a in combos])
    (OUT/'index.html').write_text((OUT/'template.html').read_text(encoding='utf8').replace('@@DATA@@',json.dumps(report,separators=(',',':'))),encoding='utf8')
    paths=['audit.csv','effects.csv','summary.csv','review_summary.csv','policy/summary.csv','policy/blocks.csv','folds.csv','features.json','fit63.py','inputs63.py','infer63.py','evaluate63.py','fusion63.py','policy63.py','check63.py','run_image.py','report63.py','template.html','index.html']
    dump(OUT/'verified.json',dict(split62=sha(H/'split.json'),frozen56=sha('stage5/stable56/stable.json'),single406=arms,lesions=100,fits=len(table(OUT/'audit.csv')),hashes={f:sha(OUT/f) for f in paths}))
    print('Verified 400 lesion overlays, 4 single runs vs batch, 25 fold rows')
if __name__=='__main__':main()

