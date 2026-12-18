"""Three group-held-out first passes and a full-data second pass, matched to raw12."""
import sys
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
A=HERE.parent/'ablation'
sys.path.insert(0,str(A))
from learn import *
import learn
import factorial as fx
from collections import defaultdict

def partition():
    rows=get(H/'fit_all.json')['rows']
    assert len(rows)==299 and len({r['sha256'] for r in rows+fx.old.cohorts()})==495
    groups=defaultdict(list)
    for r in rows:groups[r['filename_group']].append(r['image_id'])
    bins=[[],[],[]]
    for g in sorted(groups,key=lambda g:(-len(groups[g]),hashlib.sha256(g.encode()).hexdigest())):
        min(bins,key=len).extend(groups[g])
    lock(HERE/'folds.json',dict(train=sha(H/'fit_all.json'),groups=len(groups),held_out=bins,code=sha(__file__),routine=sha(A/'learn.py')))
    assert get(A/'guided/recipe.json')['experiment']==sha(A/'learn.py')
    return rows,bins
def fit(name,selected,root):
    manifest=H/'fit_all.json'
    dest=HERE/name
    # Same optimizer, augmentation, patch sampling, objective, EMA and initial seed.
    def subset(p):
        if p==manifest:return dict(get(p),rows=selected)
        return get(p)
    class Loader(learn.Sampler):
        __init__=FunctionType(learn.Sampler.__init__.__code__,dict(learn.__dict__,ROOT=root),
            '__init__',closure=learn.Sampler.__init__.__closure__)
    lock(dest/'split.json',dict(ids=[r['image_id'] for r in selected],folds=sha(HERE/'folds.json'),context=sha(root/'train_features.json')))
    trainer=FunctionType(learn.train.__code__,dict(learn.__dict__,ROOT=dest,Sampler=Loader,get=subset,
      signature=lambda name:sha(root/'train_features.json')))
    trainer('guided')
def load(folder,device='cuda'):
    d=folder/'guided'
    cfg=get(d/'complete.json')
    assert sha(d/'net.pt')==cfg['model'] and sha(d/'recipe.json')==cfg['recipe']
    recipe=get(d/'recipe.json')
    assert recipe['experiment']==sha(A/'learn.py')
    if folder!=A:assert recipe['ids']==get(folder/'split.json')['ids']
    net=architecture('guided')
    net.load_state_dict(torch.load(d/'net.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()
def oof():
    rows,bins=partition()
    for j,ids in enumerate(bins):
        name='fold'+str(j)
        train=[r for r in rows if r['image_id'] not in ids]
        hold=[r for r in rows if r['image_id'] in ids]
        assert not set(r['filename_group'] for r in train)&set(r['filename_group'] for r in hold)
        print(name,len(train),len(hold),flush=True)
        fit(name,train,A)
        net=load(HERE/name)
        for r in hold:
            rid=r['image_id']
            d=HERE/'oof'/rid
            d.mkdir(parents=True,exist_ok=True)
            src=DATA/rid/'input.npy'
            ctx=A/'training'/rid/'guided.npy'
            assert sha(src)==get(src.parent/'stamp.json')['archive'] and sha(ctx)==get(ctx.parent/'stamp.json')['archive']
            x=np.concatenate([np.load(src)[:,:,:5],np.load(ctx)],2)
            val=images_to_scores(net,x,'cuda')
            assert np.isfinite(val).all()
            np.save(d/'score.npy',val)
            lock(d/'stamp.json',dict(fold=j,source=r['sha256'],weights=sha(HERE/name/'guided/net.pt'),score=sha(d/'score.npy')))
        print('Held out',name,len(hold),flush=True)
        del net
        torch.cuda.empty_cache()
if __name__=='__main__':
    if sys.argv[1]=='oof':oof()
    elif sys.argv[1]=='second':fit('second',partition()[0],HERE)
