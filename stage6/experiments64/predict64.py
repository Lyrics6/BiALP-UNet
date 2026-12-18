from fit64 import *
from review import data
from predict import scores,quantize,load_model
from combine import VOTES
Q=P/'maps'
def network(f):
    path=WEIGHTS/('multi_'+str(f))
    cfg=get(path/'config.json')
    done=get(path/'done.json')
    assert cfg['code']==sha(P/'fit64.py') and done['sha']==sha(path/'net.pt')
    start=OUT/'models'/('BCD_'+str(f))
    assert cfg['parent']==sha(start/'net.pt')
    names=set(done['seen'])|set(get(start/'done.json')['seen'])|set(get(H/'models'/('ABD_'+str(f))/'done.json')['seen'])|set(get(H/'models/BD_warm/done.json')['seen'])
    assert names=={r['key'] for r in FIT if r['fold']!=f}
    net=model()
    net.load_state_dict(torch.load(path/'net.pt',map_location='cuda',weights_only=True))
    return net.eval()
@torch.inference_mode()
def pred(net,pix):
    v=(pix.float()-128)/48
    v=v.permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a=net(v).float().sigmoid()
        b=net(v.flip(3)).float().sigmoid().flip(3)
    return ((a+b)/2).permute(0,2,3,1)
def export(rows,nets):
    def load(r):
        if r['role'] not in ('DDR84','normal32'):return image16(r)
        rgb=read_rgb(r['image'])
        z,ok,(l,t,w,h)=features63(rgb,mat)
        full=np.full((512,512,16),128,'u1')
        full[t:t+h,l:l+w]=z
        v=np.zeros((512,512),'u1');v[t:t+h,l:l+w]=ok
        return full,v,[l,t,w,h]
    mat=np.load(OUT/'normal_pca.npz')['matrix']
    legacy={a:load_model(a,0) for a in VOTES[3:]}
    result=[]
    with ThreadPoolExecutor(4) as pool:
        for j in range(0,len(rows),6):
            batch=rows[j:j+6]
            z,ok,box=zip(*pool.map(load,batch))
            pixels=torch.from_numpy(np.stack(z)).cuda()
            valid=torch.from_numpy(np.stack(ok)).cuda()
            role=batch[0]['role']
            folds=[batch[0]['fold']] if role=='TJ' else range(1,6)
            assert all(r['fold']==batch[0]['fold'] for r in batch)
            outputs=[]
            for f in folds:
                v=pred(nets[f],pixels)*valid[:,:,:,None]
                assert torch.isfinite(v).all()
                outputs.append(v)
            if role=='cal':
                old=np.stack([quantize(scores(net,pixels[:,:,:,:8].contiguous(),'B' in a),valid) for a,net in legacy.items()],3)
            else:outputs=[torch.stack(outputs).mean(0)]
            probs=(torch.stack(outputs)*255).round().byte().cpu().numpy()
            for i,r in enumerate(batch):
                x,y,w,h=box[i];sl=np.s_[y:y+h,x:x+w]
                q=probs[:,i,y:y+h,x:x+w]
                rec=dict(r,box=box[i])
                if role=='cal':np.save(Q/(r['key']+'_old.npy'),old[i][sl])
                np.save(Q/(r['key']+'.npy'),q)
                if role in ('DDR84','normal32'):np.save(Q/(r['key']+'_z.npy'),z[i][sl])
                result.append(rec)
    print('ready',role,len(result))
    return result
if __name__=='__main__':
    setup();Q.mkdir(exist_ok=True)
    nets={k:network(k) for k in range(1,6)}
    ext=[]
    for i,(key,p,ann,path,size,_) in enumerate(data()):
        ext.append(dict(key=key,image=str(p),ann=ann,base=str(path),field=size,role='DDR84' if ann else 'normal32',fold=0,idx=i,digest=sha(p)))
    assert len({r['digest'] for r in ROWS+ext})==len(ROWS)+len(ext)
    rs=[]
    for f in range(1,6):rs+=export([r for r in ROWS if r['fold']==f],nets)
    rs+=export([r for r in ROWS if r['role']=='cal'],nets)
    rs+=export([r for r in ROWS if r['role'] in ('ddr','normal')],nets)
    rs+=export(ext,nets)
    dump(P/'records.json',rs)

