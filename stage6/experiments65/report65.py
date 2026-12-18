from core65 import *
R=D/'release'
from selection65 import NAMES
ARMS=NAMES[1:]
def spans(m):
    a=np.flatnonzero(np.diff(m.ravel().astype('i1'),prepend=0,append=0))
    assert np.diff(a.reshape(-1,2),axis=1).sum()==m.sum()
    return a.tolist()
def gallery():
    rows=table(R/'objects.csv')
    index={(r['id'],r['kind'],int(r['index']),r['arm']):int(r['hit']) for r in rows}
    out=[]
    for r in TEST65[:60]:
        k=r['key']
        with Image.open(r['ann']) as f:gt=np.array(f)
        assert len(gt)==gt.shape[1]
        before=mask_at(P/'final/cases'/k/'stage64_balanced_ABC.png')
        masks={a:mask_at(R/a/(k+'.png')) for a in ARMS}
        ls=get(D/'audit'/(k+'.json'))
        for kind,code in zip(KINDS,[2,4,1,3]):
            objects=[z for z in ls if z['kind']==kind and (z['large'] or z['before']==0)]
            if not objects:continue
            _,labels=cv2.connectedComponents(np.uint8(gt==code),connectivity=8)
            for obj in objects:
                x,y,w,h,j=[obj[c] for c in ['x','y','w','h','index']]
                side=min(len(gt),max(round(max(w,h)*1.8),round(len(gt)*(.14 if obj['large'] else .052))))
                l=max(0,min(x+(w-side)//2,len(gt)-side));t=max(0,min(y+(h-side)//2,len(gt)-side))
                sl=np.s_[t:t+side,l:l+side]
                core=labels[sl]==j
                assert int(core.sum())==obj['area'] and int((before[sl]&core).sum())==obj['before']
                record=dict(id=k,kind=kind,idx=j,low=obj['weak'],large=obj['large'],area=obj['area'],old=obj['before'],size=len(gt),x=l,y=t,side=side,diam=round(obj['diameter'],1),fold=obj['fold'],mask=spans(core),tp=spans(before[sl]&core),new={})
                for a,m in masks.items():
                    new=(m[sl]&~before[sl])
                    hit=int(np.sum(core&m[sl]));assert hit==index[k,kind,j,a]
                    record['new'][a]=dict(hit=hit,tp=spans(core&new),fp=spans(new&(gt[sl]==0)))
                out.append(record)
            del labels
    assert len(out)==440 and sum(q['large'] for q in out)==100 and sum(q['old']==0 for q in out)==350
    out.sort(key=lambda r:(-r['low'],-r['large'],r['id'],r['kind'],r['idx']))
    return out
def main():
    items=gallery()
    rows=get(R/'metrics.json')
    results={r['arm']:r for r in rows}
    for a in ARMS:
        r=results[a]
        assert sum(not q['old'] and q['new'][a]['hit']>0 for q in items)==r['all_hit']-1815
        assert sum(not q['old'] and q['new'][a]['hit']*4>=q['area'] for q in items)==r['all_new25']
    summary=[]
    for r in rows:
        key=r['arm']
        summary.append({'版本':key,'原漏检中找回':r['all_hit']-1815,'找回且覆盖至少25%':r['all_new25'],'病灶命中率':r['all_hit']/2165,
          '大病灶命中':r['large_hit'],'低对比度命中':r['weak_hit'],'低对比度覆盖至少25%':r['weak_25'],'平均像素召回率':r['TJ_recall'],
          '平均精确率':r['TJ_precision'],'Dice':r['TJ_dice'],'DDR84召回率':r['DDR84_recall'],'DDR84精确率':r['DDR84_precision'],
          'DDR20召回率':r['ddr_recall'],'DDR20精确率':r['ddr_precision'],'正常32误报面积比例':r['normal32_fp_area'],'正常16误报面积比例':r['normal_fp_area']})
    write(R/'方案对比.csv',summary)
    info=dict(items=items,metrics=results,folds=table(R/'folds.csv'),ablation=get(D/'ablation/metrics.json'))
    (D/'index.html').write_text((D/'template.html').read_text('utf8').replace('@@DATA@@',json.dumps(info,separators=(',',':'))),'utf8')
    print('verified',len(items),len(ARMS))
if __name__=='__main__':main()

