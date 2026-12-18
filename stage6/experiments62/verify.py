"""Check all splits and reconstruct candidate masks directly. Score all lesion sizes."""
from combine import *
from train import ORDER
from predict import BUDGETS
def check_training():
    rows=get(H/'split.json')
    ddr=set(r['key'] for r in rows if r['role']=='fit')
    tj={r['key']:r['fold'] for r in rows if r['role']=='TJ'}
    assert len(ddr)==299 and list(sorted(collections.Counter(tj.values()).values()))==[12]*5
    for p,d in get('stage5/stable56/release_manifest.json').items():assert sha(p)==d
    assert len(set(r['digest'] for r in rows))==475
    for r in rows:
        assert sha(r['image'])==r['digest']
        if r['role']=='TJ':assert sha(r['ann'])==r['msha']
    audit=[]
    for arm in release_arms():
        name=tag(arm)
        warm=H/'models'/(tag(arm.replace('A',''))+'_warm')
        seen0=set(get(warm/'done.json')['seen'])
        assert seen0<=ddr and get(warm/'done.json')['sha']==sha(warm/'net.pt')
        for i in range(1,6):
            path=H/'models'/(name+'_'+str(i if 'A' in arm else 0))
            cfg=get(path/'config.json');done=get(path/'done.json')
            assert cfg['parent']==sha(warm/'net.pt') and cfg['code']==sha(H/'train.py') and sha(path/'net.pt')==done['sha']
            seen=seen0|set(done['seen'])
            hold=[k for k in tj if tj[k]==i]
            assert seen==ddr.union(set(tj)-set(hold) if 'A' in arm else set())
            assert not set(hold)&seen
            audit.append(dict(arm=name,fold=i,model=path.name,model_hash=done['sha'],actual_DDR=len(ddr&seen),actual_TJ=len(seen-ddr),held_out=len(hold),overlap=len(set(hold)&seen)))
    write(H/'training_audit.csv',audit)
    return audit
BEST=['recall','size65','vote']
def check(row):
    key=row['key']
    base,field,gt,labels=reference(row)
    preds=propose(row,base,field)
    models={'5.6':base}
    def expand(a):
        h,w=a.shape
        # Independent check of nearest cell centre convention, using double precision.
        y=np.floor((np.arange(base.shape[0])+.5)*h/base.shape[0]).astype(int)
        x=np.floor((np.arange(base.shape[1])+.5)*w/base.shape[1]).astype(int)
        return base|(a[np.ix_(y,x)]>0)
    for arm in BEST:models[arm]=expand(preds[arm])
    for arm in ['ABCD','ABD']:
        score,cuts=prediction_values(row,arm)
        models[arm]=expand(mask(score,cuts[-1],get(CACHE/(key+'.json'))['box']))
    for arm,m in models.items():
        r=PHOTO[key,arm]
        assert not (base&~m).any() and np.count_nonzero(m)==int(r['pred'])
        assert np.count_nonzero(gt&m)==int(r['tp'])
        if arm in BEST[:2]+['ABCD']:
            path=H/'masks'/arm/(key+'.png')
            Image.fromarray(np.uint8(m)*255).save(path,compress_level=3)
            assert np.array_equal(mask_at(path),m)
    result=[]
    if row['role']=='TJ':
        with Image.open(row['ann']) as im:a=np.array(im)
        for j,k in enumerate(['EX','HE','MA','SE'],1):
            n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(a==j),connectivity=8)
            if n<=1:continue
            ids=z[z>0]
            sizes=st[1:,4]
            large=sizes>math.pi*(25*max(a.shape)/960)**2
            for arm,m in models.items():
                hits=np.bincount(ids[m[a==j]],minlength=n)[1:]
                if k in ('HE','SE'):
                    for idx in np.flatnonzero(large):
                        r=BLOCK[key,arm,k,int(idx+1)]
                        assert int(r['hit'])==hits[idx] and sizes[idx]==int(r['area'])
                result.append(dict(id=key,arm=arm,fold=row['fold'],kind=k,n=len(sizes),touched=int((hits>0).sum()),ge25=int((hits*4>=sizes).sum()),area=int(sizes.sum()),hit=int(hits.sum())))
            del z
    return result
def main():
    global PHOTO,BLOCK
    audit=check_training()
    for arm in BEST[:2]+['ABCD']:(H/'masks'/arm).mkdir(exist_ok=True,parents=True)
    def load(f):
        return [r for r in table(H/f) if r['arm']=='5.6' or (float(r['budget'])==.004 and r['arm'] in ['ABD','ABCD'])]+[r for r in table(H/'combine'/f) if r['arm'] in BEST]
    PHOTO={(r['id'],r['arm']):r for r in load('photos.csv')}
    BLOCK={(r['id'],r['arm'],r['kind'],int(r['index'])):r for r in load('blocks.csv')}
    rows=[r for r in sources() if r['role']!='cal']
    allsize=[]
    with ThreadPoolExecutor(2) as pool:
        for j,res in enumerate(pool.map(check,rows),1):
            allsize+=res
            if j%20==0:print(j,flush=True)
    write(H/'all_sizes.csv',allsize)
    assert len(PHOTO)==6*96
    fds=[]
    for arm in ['5.6','ABD','ABCD',*BEST]:
        for fold in range(1,6):
            p=[r for r in PHOTO.values() if r['group']=='TJ' and r['arm']==arm and int(r['fold'])==fold]
            b=[r for r in BLOCK.values() if r['group']=='TJ' and r['arm']==arm and int(r['fold'])==fold]
            assert len(p)==12
            fds.append(dict(arm=arm,fold=fold,n=len(p),recall=float(np.mean([float(r['recall']) for r in p])),precision=float(np.mean([float(r['precision']) for r in p])),dice=float(np.mean([float(r['dice']) for r in p])),blocks=len(b),touched=sum(int(r['hit'])>0 for r in b),ge25=sum(int(r['ge25']) for r in b)))
    write(H/'by_fold.csv',fds)
    dump(H/'verified.json',dict(config=sha('stage5/stable56/stable.json'),audits=len(audit),image_checks=len(PHOTO),blocks=len(BLOCK),overlap=0,files={f:sha(H/f) for f in ['all_sizes.csv','scores.json','combine/scores.json','training_audit.csv','by_fold.csv','photos.csv','blocks.csv','split.json','score.py','verify.py','combine.py','train.py','predict.py']}))
    print('verified',len(audit),len(PHOTO))
if __name__=='__main__':main()
