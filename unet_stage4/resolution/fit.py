"""Keep original guided training routine and sampler. Change only source grid."""
from prepare import *
sys.path.insert(0,str(A))
import learn
import torch

def folder(side):return HERE/'models'/str(side)
def weights(side):return (A if side==960 else folder(side))/'guided'
def train(side):
    assert side in (1536,1920)
    d=HERE/'train'/str(side)
    manifest=get(d/'manifest.json')
    assert manifest['code']==sha(HERE/'prepare.py') and manifest['train']==sha(H/'fit_all.json')
    assert get(A/'guided/recipe.json')['experiment']==sha(A/'learn.py')
    class HighRes:
        def __init__(self,rows,name):
            self.inputs=[]
            self.coords=[[] for _ in range(5)]
            self.rng=np.random.default_rng(learn.SEED)
            self.channels=12
            self.dark=False
            for idx,r in enumerate(rows):
                rid=r['image_id']
                p=d/rid/'input.npy'
                assert sha(p)==manifest['archives'][rid]
                x=np.load(p,mmap_mode='r')
                assert x.shape==(side,side,13)
                self.inputs.append(x)
                for j in range(5):
                    y=np.flatnonzero((x[:,:,12]&(1<<j)) if j<4 else (x[:,:,0]>0))
                    if y.size:
                        y=self.rng.choice(y,min(4096,len(y)),replace=False)
                        self.coords[j].append((idx,y))
            print('Samples',side,list(map(len,self.coords)),flush=True)
            assert all(self.coords)
        batch=scaled(learn.Sampler.batch,SIDE=side)
    lock(folder(side)/'source.json',dict(side=side,loader=sha(__file__),routine=sha(A/'learn.py'),code=sha(HERE/'prepare.py'),
        grid=sha(d/'manifest.json'),previous=sha(A/'guided/recipe.json')))
    same_train=scaled(learn.train,ROOT=folder(side),Sampler=HighRes,signature=lambda name:sha(d/'manifest.json'))
    same_train('guided')
def network(side,device='cuda'):
    d=weights(side)
    meta=get(d/'complete.json')
    assert meta['recipe']==sha(d/'recipe.json') and meta['model']==sha(d/'net.pt')
    cfg=get(d/'recipe.json')
    assert cfg['experiment']==sha(A/'learn.py')
    for k,v in cfg['code'].items():assert sha(H/k)==v
    ref=get(A/'guided/recipe.json')
    assert all(cfg[k]==ref[k] for k in ('ids','protocol','seed','batch','steps','patch','code','mode'))
    net=learn.architecture('guided')
    net.load_state_dict(torch.load(d/'net.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()
if __name__=='__main__':
    for side in [1536,1920]:
        while not (HERE/'train'/str(side)/'manifest.json').exists():time.sleep(2)
        train(side)
