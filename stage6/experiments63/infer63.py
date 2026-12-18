from fit63 import *
from predict import scores,quantize,calibrate,sources
def load(arm,fold):
    folder=WEIGHTS/(arm+'_'+str(fold))
    cfg=get(folder/'config.json')
    done=get(folder/'done.json')
    assert cfg['code']==sha(OUT/'fit63.py') and cfg['data']==sha(OUT/'features.json') and done['sha']==sha(folder/'net.pt')
    parent=H/'models'/('ABD_'+str(fold))
    assert sha(parent/'net.pt')==cfg['parent']
    seen=set(done['seen'])|set(get(parent/'done.json')['seen'])|set(get(H/'models/BD_warm/done.json')['seen'])
    assert seen=={r['key'] for r in ROWS if r['role']=='fit' or r['role']=='TJ' and r['fold']!=fold}
    net=model()
    net.load_state_dict(torch.load(folder/'net.pt',map_location='cuda',weights_only=True))
    return net.eval()
def gate(arm):
    return torch.tensor(channels(arm),device='cuda',dtype=torch.bool).reshape(1,1,1,16)
def main():
    setup()
    records=sources()
    pixels=[];ok=[];neg=[];tot=[]
    for r in records:
        a=np.load(CACHE/(r['key']+'.npy'))
        pixels.append(np.concatenate([a[:,:,:8],np.load(DATA/(r['key']+'.npy'))],2))
        ok.append(a[:,:,10].copy())
        if r['role']=='cal':
            neg.append((a[:,:,10]==1)&(a[:,:,11]==0));tot.append(int(a[:,:,10].sum()))
    pixels=torch.from_numpy(np.stack(pixels)).cuda()
    valid=torch.from_numpy(np.stack(ok)).cuda()
    cal=[i for i,r in enumerate(records) if r['role']=='cal']
    ext=[i for i,r in enumerate(records) if r['role'] in ('ddr','normal')]
    assert len(cal)==80 and len(ext)==36
    audit=[]
    for arm in VAR:
        path=OUT/'scores'/arm
        path.mkdir(parents=True,exist_ok=True)
        data=torch.where(gate(arm),pixels,128)
        cuts={}
        val=torch.zeros((len(records),512,512),device='cuda')
        for fold in range(1,6):
            net=load(arm,fold)
            tj=[i for i,r in enumerate(records) if r['role']=='TJ' and r['fold']==fold]
            assert len(tj)==12
            ids=tj+cal+ext
            q=torch.cat([scores(net,data[ids[i:i+6]],True) for i in range(0,len(ids),6)])
            assert torch.isfinite(q).all()
            val[tj]=q[:12]
            val[cal+ext]+=q[12:]/5
            cuts[str(fold)]=calibrate(quantize(q[12:92],valid[cal]),neg,tot)['cuts']
            audit.append(dict(arm=arm,fold=fold,sha=sha(WEIGHTS/(arm+'_'+str(fold))/'net.pt'),fit=299,train_TJ=48,test_TJ=12,overlap=0,threshold=cuts[str(fold)][-1]))
        cuts['ensemble']=calibrate(quantize(val[cal],valid[cal]),neg,tot)['cuts']
        for i,r in enumerate(records):
            if r['role']!='cal':np.save(path/(r['key']+'.npy'),quantize(val[i],valid[i]))
        dump(path/'done.json',dict(cuts=cuts,source=sha(__file__)))
        print(arm,cuts['ensemble'])
    write(OUT/'audit.csv',audit)
if __name__=='__main__':main()

