from prepare import *
import statistics,collections
def spans(a):
    u=np.flatnonzero(np.diff(a.ravel().astype('i1'),prepend=0,append=0))
    assert np.diff(u.reshape(-1,2),axis=1).sum()==a.sum()
    return u.tolist()
def main():
    arms=['recall','size65','ABCD']
    raw=get(H/'scores.json');extra=get(H/'combine/scores.json')
    allrows=table(H/'all_sizes.csv')
    objects={(r['arm'],float(r['budget'])):r for r in table(H/'object_summary.csv')}
    for r in raw:
        if r['group']=='TJ':
            counts=objects[r['arm'],r['budget']]
            for metric in ['touched','ge25']:
                r['objects_'+metric]=int(counts[metric])
    effects=[]
    for b in [.0008,.002,.004]:
        cov={('' if r['arm']=='plain' else r['arm']):r for r in raw if r['group']=='TJ' and r['budget']==b}
        for letter in 'ABCD':
            fields=['recall','precision','dice','HE_coverage','SE_coverage','all_missed','all_ge25','objects_touched','objects_ge25']
            val=dict(budget=b,factor=letter)
            for key in fields:
                v=[cov[''.join(sorted(a+letter))][key]-r[key] for a,r in cov.items() if letter not in a]
                assert len(v)==8
                val[key]=statistics.mean(v)
            effects.append(val)
    write(H/'effects.csv',effects)
    m=table(H/'review.csv')
    control=[]
    for g in ['DDR84','normal32']:
        for arm in ['5.6','recall','size65','vote','support']:
            rows=[r for r in m if r['arm']==arm and r['group']==g]
            control.append(dict(group=g,arm=arm,n=len(rows),**{c:statistics.mean(float(r[c]) for r in rows) for c in ['recall','precision','dice','fp_area']}))
    write(H/'review_summary.csv',control)
    records=table(H/'combine/blocks.csv')+[r for r in table(H/'blocks.csv') if r['arm']=='ABCD' and float(r['budget'])==.004]
    block={(r['id'],r['kind'],int(r['index']),r['arm']):r for r in records}
    old=table(BASE/'lesions.csv')
    assert len(old)==100
    examples=[]
    for photo in table(TJ/'pairs60.csv'):
        key=photo['id']
        with Image.open(photo['annotation']) as im:gt=np.array(im)
        base=mask_at(BASE/'runs'/key/'stable_native.png')
        masks={a:mask_at(H/'masks'/a/(key+'.png')) for a in arms}
        for r in [v for v in old if v['id']==key]:
            x,y,w,h,area=(int(r[k]) for k in ('x','y','width','height','area'))
            code=2 if r['kind']=='HE' else 4
            n,z,stats,_=cv2.connectedComponentsWithStats(np.uint8(gt[y:y+h,x:x+w]==code),connectivity=8)
            j,=[i for i in range(1,n) if tuple(stats[i])==(0,0,w,h,area)]
            side=min(max(round(max(w,h)*1.6),round(140*max(gt.shape)/960)),min(gt.shape))
            left=max(0,min(x+(w-side)//2,gt.shape[1]-side))
            top=max(0,min(y+(h-side)//2,gt.shape[0]-side))
            crop=np.s_[top:top+side,left:left+side]
            obj=np.zeros((side,side),bool)
            obj[y-top:y+h-top,x-left:x+w-left]=z==j
            assert int(base[crop][obj].sum())==int(r['hit'])
            item=dict(id=key,kind=r['kind'],idx=int(r['index']),d=round(float(r['diameter960']),2),area=area,old=int(r['hit']),fold=next(i['fold'] for i in table(H/'folds.csv') if i['id']==key),size=gt.shape[0],side=side,x=left,y=top,low=int(r['low6']),core=spans(obj),before=spans(obj&base[crop]),new={})
            for arm,mask in masks.items():
                gain=mask[crop]&~base[crop]
                hit=int(mask[crop][obj].sum())
                assert hit==int(block[key,r['kind'],int(r['index']),arm]['hit'])
                item['new'][arm]=dict(hit=hit,tp=spans(gain&obj),fp=spans(gain&(gt[crop]==0)))
            examples.append(item)
    allhits=[]
    for arm in ['5.6','ABD','ABCD','recall','size65','vote']:
        for k in ['all','HE','SE','MA','EX']:
            subset=[r for r in allrows if r['arm']==arm and k in ('all',r['kind'])]
            totals={f:sum(int(r[f]) for r in subset) for f in ['n','touched','ge25','area','hit']}
            allhits.append(dict(arm=arm,kind=k,**totals))
    write(H/'all_sizes_summary.csv',allhits)
    values=dict(raw=raw,extra=extra,review=control,effects=effects,folds=table(H/'by_fold.csv'),allhits=allhits,items=examples)
    template=(H/'index.template').read_text(encoding='utf8')
    (H/'index.html').write_text(template.replace('@@VALUES@@',json.dumps(values,ensure_ascii=False,separators=(',',':'))),encoding='utf8')
if __name__=='__main__':main()
