from common64 import *
FD=P/'final'
def spans(a):
    ends=np.flatnonzero(np.diff(a.ravel().astype('i1'),prepend=0,append=0))
    assert np.diff(ends.reshape(-1,2),axis=1).sum()==a.sum()
    return ends.tolist()
def main():
    arms=['balanced_ABC','balanced_AB','moderate_ABC','full_ABC']
    idx={(r['id'],r['kind'],r['index'],r['level']+'_'+r['arm']):r for r in table(FD/'blocks.csv')}
    items=[]
    photos=table(BASE/'lesions.csv')
    for p in table(TJ/'pairs60.csv'):
        key=p['id']
        with Image.open(p['annotation']) as im:gt=np.array(im)
        assert gt.shape[0]==gt.shape[1] and sha(p['image'])==p['sha256']
        old=mask_at(OUT/'policy/guard'/(key+'.png'))
        preds={a:mask_at(FD/'cases'/key/('stage64_'+a+'.png')) for a in arms}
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
                obj['new'][a]=dict(hit=hit,kept=spans(before&pred[sl]),tp=spans(gain&m),fp=spans(gain&(gt[sl]==0)))
            items.append(obj)
    assert len(items)==100 and sum(not i['old'] for i in items)==11 and sum(i['low'] for i in items)==6
    results=get(FD/'metrics.json')
    rows={r['level']+'_'+r['arm']:r for r in results}
    payload=dict(rows=rows,items=items,folds=table(FD/'folds.csv'),types=table(FD/'type_calibrated.csv'),original=table(FD/'type_matrix.csv'))
    (P/'index.html').write_text((P/'template.html').read_text('utf8').replace('@@DATA@@',json.dumps(payload,separators=(',',':'))),'utf8')
    print('100 blocks verified, page ready')
    for k in ['072','395']:
        root=FD/'cases'/('TJDR_train_'+k)
        demo=P/('demo'+k)
        for a in arms:
            path='stage64_'+a+'.png'
            assert np.array_equal(mask_at(root/path),mask_at(demo/path))
        if k=='072':
            with Image.open(root/'types_calibrated.png') as f,Image.open(demo/'balanced/types_calibrated.png') as g:
                assert np.array_equal(np.array(f),np.array(g))
    rec=get(FD/'checks.json')
    rec['single_image_tests']=['072','395']
    rec['files']={f.name:sha(f) for f in list(P.glob('*.py'))+list(FD.glob('*.csv'))+[P/'index.html',P/'template.html']}
    dump(FD/'checks.json',rec)
    print('2 replays and calibrated type map verified')
if __name__=='__main__':main()

