"""Score predictions only after their creation. All counts are at native resolution."""
from predict import *
from collections import Counter
orig={x['id']:x for x in rows(F/'photos.csv') if x['arm']=='joint'}
orig.update({x['image']:x for x in teachers})
ref={x['id']:x for x in rows(D/'predictions.csv')}
official={f.stem:f for f in Path('extension_restart_20261211/data_sources/A. Segmentation').rglob('*.tif')}
tjobj={(r['id'],r['kind'],int(r['index'])):r for r in rows(F/'objects.csv') if r['arm']=='joint'}
def truth(rec):
    if rec['role']=='IDRiD':
        for c in ('MA','EX','HE','SE'):
            f=official.get(rec['label']+'_'+c)
            if f:yield c,mask(f)
    elif rec['role']=='TJ':
        a=np.array(Image.open(rec['ann']))
        for i,c in enumerate(('EX','HE','MA','SE'),1):yield c,a==i
    elif rec['ann']:
        for c,f in rec['ann'].items():yield c,mask(f)
def score(rec):
    k=rec['key'];role=rec['role'];base=orig[k]
    with np.load(U/(k+'.npz')) as a:
        l,t,r,b=a['crop'];votes=a['cuts']
    sl=np.s_[t:b,l:r]
    path=files(rec)[1]
    assert ref[k]['baseline']==sha(path)
    pred=mask(path)
    gt=np.zeros_like(pred)
    area=0;od=np.zeros_like(votes,bool)
    if role=='IDRiD':
        manual=mask(official[rec['label']+'_OD'])
        area=int(manual.sum())
        od=manual[sl]
    cuts=[(votes[pred[sl]]&(1<<i))!=0 for i in range(len(ARMS))]
    target=pred[sl]
    areas=[];hits=[];keys=[];changes=[]
    for kind,g in truth(rec):
        gt|=g
        num,cc,st,_=cv2.connectedComponentsWithStats(g.astype('uint8'),connectivity=8)
        sizes=st[1:,4];h=np.bincount(cc[pred],minlength=num)[1:]
        if role=='TJ':
            for j,(x,y) in enumerate(zip(sizes,h),1):
                item=tjobj[k,kind,j]
                assert (int(item['area']),int(item['hit']))==(x,y)
        keys.extend((kind,j) for j in range(1,num))
        areas.extend(sizes);hits.extend(h)
        ids=cc[sl][target]
        changes.append(np.array([np.bincount(ids[cut],minlength=num)[1:] for cut in cuts]))
        del cc
    tp=int(gt[pred].sum());fp=int(pred.sum())-tp;sz=int(gt.sum())
    assert (tp,fp,sz)==(int(base['tp']),int(base['fp']),int(base['gt']) if 'gt' in base else int(base['fn'])+tp),k
    if role=='IDRiD':assert len(hits)==int(base['blocks']) and np.count_nonzero(hits)==int(base['hit'])
    area0=np.array(areas);hit0=np.array(hits)
    lost=np.concatenate(changes,1) if changes else np.zeros((len(ARMS),0),int)
    assert (lost<=hit0).all()
    gg=gt[sl][target];inside=od[target]&~gg
    rows1=[];objects=[]
    for i,(arm,cut) in enumerate(zip(ARMS,cuts)):
        dt=int(gg[cut].sum());df=int(cut.sum())-dt
        tp1=tp-dt;fp1=fp-df
        new=hit0-lost[i]
        flagged=np.flatnonzero(lost[i])
        for j in flagged:
            kind,index=keys[j]
            changes0=dict(id=k,group=role,arm=arm,kind=kind,index=index,area=areas[j],before=hits[j],after=new[j],missed=int(new[j]==0),lost25=int(4*new[j]<areas[j]<=4*hits[j]))
            objects.append(changes0)
        disc=(votes&(1<<i))!=0
        rows1.append(dict(id=k,group=role,fold=rec['fold'],arm=arm,tp=tp1,fp=fp1,gt=sz,removed_tp=dt,removed_fp=df,
            recall=tp1/max(sz,1),precision=tp1/max(1,tp1+fp1),dice=2*tp1/max(1,sz+tp1+fp1),
            fp_area=fp1/int(base['field']) if 'field' in base else 0,
            blocks=len(hits),hit=int((new>0).sum()),cover25=int((4*new>=area0).sum()),missed=int(((new==0)&(hit0>0)).sum()),
            od_fp=int(inside[~cut].sum()),od_dice=2*int((od&disc).sum())/max(1,area+int(disc.sum())) if role=='IDRiD' and arm in ('A','B','AB') else 0))
    return rows1,objects
def aggregate(data):
    out=[]
    for group in ['IDRiD','TJ','DDR84','ddr','normal32','normal','DDR','RFMiD']:
        for arm in ARMS:
            part=[q for q in data if q['arm']==arm and q['group'] in {'DDR':['DDR84','ddr'],'RFMiD':['normal32','normal']}.get(group,[group])]
            out.append(dict(group=group,arm=arm,n=len(part),
                **{k:sum(z[k] for z in part) for k in ['removed_tp','removed_fp','od_fp','blocks','hit','cover25','missed','tp','fp']},
                **{k:np.mean([z[k] for z in part]) for k in ['recall','precision','dice','fp_area','od_dice']},
                affected=sum(bool(z['removed_tp']) for z in part)))
    write('summary.csv',out)
    return out
if __name__=='__main__':
    result=[];affected=[]
    with ThreadPoolExecutor(3) as ex:
        for i,(a,b) in enumerate(ex.map(score,records),1):
            result+=a;affected+=b
            if i%30==0:print('verified',i)
    assert len(result)==227*16
    write('photos.csv',result);write('affected_blocks.csv',affected)
    out=aggregate(result)
    for g in ('IDRiD','TJ','DDR','RFMiD'):
        print(g)
        for x in out:
            if x['group']==g and x['arm'] in ('joint','A','B','C','AB','BD','BC','BCD','ABCD'):
                print(x['arm'],x['removed_tp'],x['removed_fp'],x['od_fp'],x['missed'],round(x['dice'],5),round(x['od_dice'],4))
