"""Use held-out predictions for the development set and average logits elsewhere."""
from fit45 import *
QUANT45=256
@torch.inference_mode()
def predict45(nets,x,device):
    batch=torch.from_numpy(x).to(device)
    out=[]
    for t in batch.split(16384):
        z=sum(n(t) for n in nets)/len(nets)
        out.append(z)
    z=torch.cat(out,1)
    assert torch.isfinite(z).all()
    return torch.round(z*QUANT45).clamp(-32767,32767).short().cpu().numpy()
def infer45():
    torch.set_num_threads(2)
    cfg=design45()
    nets=[load45(j,'cuda') for j in range(4)]
    start=time.monotonic()
    for i,r in enumerate(ordered45(),1):
        rid=r['image_id']
        d=C45/rid
        while not (d/'stamp.json').exists():
            if time.monotonic()-start>1200:raise TimeoutError(rid)
            time.sleep(2)
        held=[j for j,v in enumerate(cfg['heldout']) if rid in v]
        assert len(held)==int(r['role']=='lesion_dev')
        ids=held or list(range(4))
        sig=dict(code=sha(__file__),heads=[sha(MODELS45/str(j)/'model.pt') for j in ids],features=sha(d/'stamp.json'),folds=ids)
        if (d/'scores.json').exists():
            assert get(d/'scores.json')==dict(sig=sig,value=sha(d/'scores.npy'))
            continue
        z=predict45([nets[j] for j in ids],features45(rid),'cuda')
        np.save(d/'scores.npy',z)
        save(d/'scores.json',dict(sig=sig,value=sha(d/'scores.npy')))
        if i%20==0:print(i,round(time.monotonic()-start,1))
    print('complete')
if __name__=='__main__':infer45()
