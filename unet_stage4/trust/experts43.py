"""OOF expert responses at the raw12 input grid. Use exactly the stage 4.2 partitions."""
from pathlib import Path
import sys
T=Path(__file__).resolve().parent
FB=T.parent/'feedback'
sys.path.insert(0,str(FB))
from crossfit import *
import train as raw
import network as nw
from types import FunctionType

def folder(j):return T/'raw_folds'/str(j)
def fit_raw(j,rows):
    d=folder(j)
    d.mkdir(parents=True,exist_ok=True)
    for f in ['data.py','network.py','train.py']:
        if not (d/f).exists():(d/f).write_bytes((H/f).read_bytes())
        assert sha(d/f)==sha(H/f)
    lock(d/'fit_all.json',dict(rows=rows,source=sha(H/'data.py'),folds=sha(FB/'folds.json')))
    fit=FunctionType(raw.train.__code__,dict(raw.__dict__,H=d))
    fit('fit_all')
    net=d/'models/fit_all'
    assert get(net/'recipe.json')['ids']==[r['image_id'] for r in rows]
    assert get(net/'complete.json')['model']==sha(net/'net.pt')
    return nw.load_net(net/'net.pt','cuda')
def oof():
    rows,bins=partition()
    torch.set_num_threads(2)
    for j,held in enumerate(bins):
        train=[r for r in rows if r['image_id'] not in held]
        valid=[r for r in rows if r['image_id'] in held]
        assert not {r['filename_group'] for r in train}&{r['filename_group'] for r in valid}
        old=FB/('fold'+str(j))
        assert get(old/'split.json')['ids']==[r['image_id'] for r in train]
        print('Fold',j,len(train),len(valid),flush=True)
        net=fit_raw(j,train)
        guided=load(old)
        torch.backends.cudnn.benchmark=False
        for i,r in enumerate(valid,1):
            rid=r['image_id']
            d=T/'oof'/rid
            d.mkdir(exist_ok=True,parents=True)
            ctx=FB/'training'/rid
            first=FB/'oof'/rid
            rec=get(first/'stamp.json')
            assert rec['fold']==j and rec['weights']==sha(old/'guided/net.pt')
            assert rec['score']==sha(first/'score.npy')
            assert get(ctx/'stamp.json')['oof']==sha(first/'stamp.json')
            assert get(ctx/'stamp.json')['files']['guided.npy']==sha(ctx/'guided.npy')
            src=DATA/rid/'input.npy'
            assert get(src.parent/'stamp.json')['archive']==sha(src)
            ident=dict(source=r['sha256'],fold=j,code=sha(__file__),raw=sha(folder(j)/'models/fit_all/net.pt'),first=sha(first/'stamp.json'),context=sha(ctx/'stamp.json'))
            if (d/'stamp.json').exists():
                m=get(d/'stamp.json')
                assert m['identity']==ident and m['scores']==sha(d/'scores.npy')
                continue
            x=np.load(src)[:,:,:5]
            r0=images_to_scores(net,x,'cuda')
            r1=np.load(first/'score.npy')
            r2=images_to_scores(guided,np.concatenate([x,np.load(ctx/'guided.npy')],2),'cuda')
            scores=np.stack([r0,r1,r2],-1)
            assert np.isfinite(scores).all() and 0<=scores.min()<=scores.max()<=1
            np.save(d/'scores.npy',scores)
            save(d/'stamp.json',dict(identity=ident,scores=sha(d/'scores.npy')))
        del net,guided
        torch.cuda.empty_cache()
        print('Scored held-out',j,len(valid),flush=True)
    lock(T/'oof.json',dict(folds=sha(FB/'folds.json'),code=sha(__file__),archives={r['image_id']:sha(T/'oof'/r['image_id']/'stamp.json') for r in rows}))
if __name__=='__main__':oof()
