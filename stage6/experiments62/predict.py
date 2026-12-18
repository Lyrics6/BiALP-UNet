"""OOF specialist scores. Calibration sees only the 80 DDR development labels."""
from train import *
SCORES=H/'scores'
SCALE=10000
def load_model(arm,fold):
    path=WEIGHTS/(tag(arm)+'_'+str(fold))
    cfg=get(path/'config.json')
    assert cfg['arm']==arm and cfg['fold']==fold and cfg['code']==sha(H/'train.py')
    rec=get(path/'done.json')
    assert rec['sha']==sha(path/'net.pt')
    net=model(arm)
    net.load_state_dict(torch.load(path/'net.pt',weights_only=True,map_location='cuda'))
    return net.eval()
@torch.inference_mode()
def scores(net,b,wide):
    a=(b.float()-128)/48
    def predict(z):
        outs=[]
        for flip in (False,True):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=net((z.flip(2) if flip else z).permute(0,3,1,2).contiguous(memory_format=torch.channels_last))
            p=y.float().sigmoid()
            outs.append(p.flip(3) if flip else p)
        return (outs[0]+outs[1])*.5
    p=predict(a)
    if wide:
        s=F.avg_pool2d(a.permute(0,3,1,2),2).permute(0,2,3,1)
        p=.5*p+.5*F.interpolate(predict(s),scale_factor=2,mode='bilinear',align_corners=False)
    p=F.avg_pool2d(p.amax(1,keepdim=True),5,stride=1,padding=2)
    return p[:,0]
def quantize(p,ok):
    return (p*ok*SCALE).round().to(torch.int16).cpu().numpy().astype('uint16')
def calibrate(pred,neg,tot):
    # Mean outside-label area / image field across 80 images. Count only predictions
    # with original-image support and before the connected area filter.
    hist=np.zeros(SCALE+1,'f8')
    for arr,valid,n in zip(pred,neg,tot):
        hist+=np.bincount(arr[valid],minlength=SCALE+1)/(n*len(pred))
    gt=np.r_[np.cumsum(hist[::-1])[::-1][1:],0.]
    ts=[int(np.flatnonzero(gt<=budget)[0]) for budget in BUDGETS]
    return dict(cuts=ts,cal_fractions=[float(gt[t]) for t in ts])
def mask(score,cut,box):
    x,y,w,h=box
    keep=np.uint8(score[y:y+h,x:x+w]>cut)
    n,z,stats,_=cv2.connectedComponentsWithStats(keep,connectivity=8)
    valid=stats[:,4]>=12
    valid[0]=False
    return np.uint8(valid[z])
def release_arms():
    return [v for combo in ORDER for v in (combo,'A'+combo)]
def sources():
    rows=get(H/'split.json')
    return [r for r in rows if r['role']!='fit']
def main():
    setup()
    SCORES.mkdir(exist_ok=True)
    assert get(H/'design.json')['budgets']==BUDGETS
    rows=sources()
    assert len(rows)==176
    cal=[i for i,r in enumerate(rows) if r['role']=='cal']
    check=[i for i,r in enumerate(rows) if r['role'] in ('ddr','normal')]
    targets=[i for i,r in enumerate(rows) if r['role']=='TJ']
    assert len(cal)==80 and len(targets)==60
    pixels=[];ok=[];neg=[];tot=[]
    for r in rows:
        a=np.load(CACHE/(r['key']+'.npy'))
        pixels.append(torch.from_numpy(a[:,:,:8].copy()).cuda())
        ok.append(torch.from_numpy(a[:,:,10].copy()).cuda())
        if r['role']=='cal':
            neg.append((a[:,:,10]==1)&(a[:,:,11]==0))
            tot.append(int(a[:,:,10].sum()))
    pixels=torch.stack(pixels)
    ok=torch.stack(ok)
    for arm in release_arms():
        folder=SCORES/tag(arm)
        folder.mkdir(exist_ok=True)
        if (folder/'done.json').exists():
            assert get(folder/'done.json')['code']==sha(Path(__file__))
            continue
        start=time.time()
        value=torch.zeros((len(rows),512,512),device='cuda')
        thresholds={}
        folds=list(range(1,6)) if 'A' in arm else [0]
        for fold in folds:
            f=WEIGHTS/(tag(arm)+'_'+str(fold))/'done.json'
            while not f.exists():
                if time.time()-start>900:raise TimeoutError(f)
                time.sleep(2)
            net=load_model(arm,fold)
            tst=[i for i in targets if not fold or rows[i]['fold']==fold]
            assert len(tst)==60//len(folds)
            seen=get(f)['seen']
            assert not set(r['key'] for r in rows if r['role']!='TJ' or r['fold']==fold).intersection(seen)
            want=set(rows[i]['key'] for i in targets if rows[i]['fold']!=fold) if fold else set()
            assert {s for s in seen if s.startswith('TJDR')}==want
            order=tst+cal+check
            output=[]
            for j in range(0,len(order),6):
                output.append(scores(net,pixels[order[j:j+6]],'B' in arm))
            result=torch.cat(output)
            assert torch.isfinite(result).all()
            value[tst]=result[:len(tst)]
            value[cal+check]+=result[len(tst):]/len(folds)
            thresholds[str(fold)]=calibrate(quantize(result[len(tst):len(tst)+len(cal)],ok[cal]),neg,tot)
            del net,result,output
        thresholds['ensemble']=calibrate(quantize(value[cal],ok[cal]),neg,tot)
        for i in targets+check:
            r=rows[i]
            q=quantize(value[i],ok[i])
            np.save(folder/(r['key']+'.npy'),q)
        dump(folder/'done.json',dict(code=sha(Path(__file__)),design=sha(H/'design.json'),thresholds=thresholds))
        print(tag(arm),round(time.time()-start,1),[a['cuts'] for a in thresholds.values()],flush=True)
if __name__=='__main__':main()
