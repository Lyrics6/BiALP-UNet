"""BiALP-UNet 联合版. Apply the joint detector to the frozen upstream output."""
import json,sys,os,hashlib,joblib
from pathlib import Path
from PIL import Image
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE.parent/'experiments651'))
sys.path.insert(0,str(BASE.parent/'experiments64'))
import policy as od
import predict64 as multi
from inputs63 import read_rgb,features63,grey,pca,features
from train import model as prior_net,setup
from kernels import *

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(path.read_text('utf-8-sig'))
def mask(path):
    with Image.open(path) as im:return np.asarray(im.convert('L'))>0

def init_weights():
    for rel,sha in read(BASE/'weights.json').items():
        file=ROOT/rel
        if not file.is_file() or digest(file)!=sha:
            raise RuntimeError('Missing or changed joint weights. Run install_weights.py with the joint models ZIP. '+rel)

def load(model,path):
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return model.to('cuda',memory_format=torch.channels_last).eval()
def crop_tensor(z,box):
    l,t,w,h=box
    im=np.full((512,512,16),128,'u1')
    im[t:t+h,l:l+w]=z
    return torch.from_numpy(im[None]).cuda()
def combine_crops(features,folds,coords):
    num=np.zeros((512,512,2),'f');den=np.zeros((512,512,1),'f')
    if not coords:return num
    n=192
    window=np.maximum(.015,np.outer(np.hanning(n),np.hanning(n))).astype('f')
    v=((torch.stack([features[y:y+n,x:x+n] for x,y in coords]).float()-128)/52).permute(0,3,1,2)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        def predict(f):
            net=load(Refiner(),BASE.parent/f'c1_b1/models/c1_{f}.pt')
            return net(v).float().sigmoid()+net(v.flip(3)).float().sigmoid().flip(3)
        q=sum(predict(f) for f in folds)/(2*len(folds))
    for m,(x,y) in zip(q.permute(0,2,3,1).cpu().numpy(),coords):
        num[y:y+n,x:x+n]+=m*window[:,:,None]
        den[y:y+n,x:x+n]+=window[:,:,None]
    return (num/np.maximum(.001,den)).astype('f2').astype('f')
def trees(features,folds,kind):
    models=[]
    for f in folds:
        name=f'c1_gate/classifiers/g{f}.joblib' if kind=='HE' else f'free_candidates/models/fold{f}.joblib'
        clf=joblib.load(BASE.parent/name);clf.n_jobs=4
        models.append(clf.predict_proba(features))
    return np.mean(models,0)

def adaptive(rgb,z,v,box,folds,base,heat,sl,excluded,pixels,centers):
    l,t,w,h=box
    cut=np.s_[t:t+h,l:l+w]
    prior=load(prior_net('BCD'),BASE.parent/'experiments62/models/BCD_0/net.pt')
    aug=assemble(pixels,prior)[0]
    coords,x=describe_c1(aug.cpu().numpy(),rgb,v,box)
    signal=spatial(coords,trees(x,folds,'HE')[:,1] if len(x) else [],np.array(v.shape))
    xy=[(x,y) for y in range(0,321,80) for x in range(0,321,80)]
    delta=np.zeros_like(base)
    if signal.max()>=.4:
        seed=np.zeros((512,512),'f')
        seed[cut]=cv2.resize(base.astype('f'),(w,h),interpolation=cv2.INTER_AREA)
        roi=[(x,y) for x,y in xy if seed[y+20:y+172,x+20:x+172].sum()>=3]
        delta=c1(combine_crops(aug,folds,roi)[cut],heat,base)['C1']&~base
        delta[sl][excluded]=False
        allowed=use_map(signal,.4,np.array(v.shape))
        delta&=cv2.resize(allowed.astype('u1'),base.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
    scan=combine_crops(aug,folds,xy)[cut]
    # The original study rescored a shared neighbourhood around the union of all candidate maps.
    # Preserve that support exactly. Only MHW contributes a mask after local review.
    batch=((pixels.float()-128)/48).permute(0,3,1,2)
    batch=batch.repeat(5,1,1,1)
    batch=torch.cat([batch,batch.flip(3)],0)
    union=generate(z,v,scan,heat)[2].any(2)
    for arm in ['B','M','W','WC','MH','MHC','MHW','MHWC']:
        def mix(f):
            model=load(AnatomyNet(arm,f),BASE.parent/f'mixed_semantics/models/{arm}{f}.pt')
            return model(batch)[0].sigmoid()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            u=sum(mix(f) for f in folds)
            p=(u[:1]+u[5:6].flip(3))/(2*len(folds))
        out=(255*p.permute(0,2,3,1)).round().byte().cpu().numpy()[0][cut]*v[:,:,None]
        raw=generate(z,v,scan,out)[2]
        union|=raw.any(2)
        if arm=='MHW':mhw=out;candidate=raw
    y,x=np.where(cv2.dilate(union.astype('u1'),np.ones((5,5),'u1')))
    evidence=np.zeros((*v.shape,4),'f')
    if len(y):
        prob=trees(describe(z,v,y,x),folds,'local')
        evidence[y,x]=.5*(1-prob[:,:1])+.5*prob[:,1:]
    local=np.rint((.60*evidence+.40*cv2.blur(evidence,(3,3)))*65535).astype('u2')
    candidate[:,:,3]=False
    args=(base,delta,centers,v,z,candidate,local,scan[:,:,0])
    maps,_=generate_maps(mhw.astype('f')/255,*args)
    ctx,_=variants(*args,maps,signal)
    plus=make_typed(mhw,z,candidate,local,maps,ctx)
    new=cv2.resize(plus.astype('u1'),base.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)>0
    new[sl][excluded]=False
    return base|delta|new

def semantic(src):
    data,(l,t,w,h),ok=patch(src)
    model=load(net_for('semantic'),BASE.parent/'illumination_anatomy/competition/semantic.pt')
    x=((torch.from_numpy(data[None]).cuda().float()-128)/48).permute(0,3,1,2)
    x=x.repeat(3,1,1,1).contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=(model(x).float().softmax(1)+model(x.flip(3)).float().softmax(1).flip(3))*.5
    score=(p[0,-1]*255).round().byte().cpu().numpy()[t:t+h,l:l+w]*ok
    struct=p[0,:-1].argmax(0).byte().cpu().numpy()[t:t+h,l:l+w]
    return score,struct,ok

def small(m):
    _,cc,st,_=cv2.connectedComponentsWithStats(m.astype('u1'),connectivity=8)
    keep=st[:,4]*(960/max(m.shape))**2<=np.pi*5**2
    keep[0]=False
    return keep[cc]

def invalid(src,v):
    if v.mean()<.94:return False
    img=cv2.resize(src,v.shape[::-1],interpolation=cv2.INTER_AREA)
    top=img.max(2);gray=(top-img.min(2)<=5)&(top<=55)&v
    _,lab=cv2.connectedComponents(gray.astype('u1'),connectivity=8)
    ids=np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
    return np.isin(lab,ids[ids!=0]).mean()>.03

def edit(src,old,roi,excluded,sl,folds,fold,feat,an,score,mat):
    col,v,_=features(src,768)
    h,w=v.shape
    green,vo=grey(cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA))
    residual=np.stack([pca(green,vo,i,mat)[0]*gain for i,gain in [(128,7),(65,6)]],2)
    chan=np.uint8(np.clip(residual+128,0,255));chan[~v]=128
    data=np.zeros((1,768,768,13),'u1')
    data[0,:h,:w]=np.dstack([col,chan,score,an,v])
    x=planes(torch.from_numpy(data).cuda().repeat(4,1,1,1)).permute(0,3,1,2)
    def run(f):
        net=Net(False)
        net.down[0][0]=nn.Conv2d(16,16,3,padding=1,bias=False)
        net.head=nn.Conv2d(16,2,1)
        net=load(net,BASE.parent/f'semantic_edit/models/edit{f}.pt')
        return .5*(net(x).float().sigmoid()+net(x.flip(3)).float().sigmoid().flip(3))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=torch.stack([run(f) for f in folds]).mean(0)
    q=(out[0]*4095).round().short().permute(1,2,0).cpu().numpy().astype('u2')
    raw=quantize(q[:h,:w],v)
    cuts=read(BASE/'cuts.json')[fold]
    def proposed(i):
        m=np.zeros_like(old);m[roi]=cv2.resize(raw[:,:,i],src.shape[1::-1])>=cuts[i]
        return m
    add=proposed(0)&~old
    add[sl][excluded]=False
    if invalid(src,v):add[:]=False
    veto=proposed(1)&old&~small(old)
    return (old&~veto)|add

def fuse(base,z,heat,sem,ok,an,score,bb,folds):
    l,t,w,h=bb
    H,W=base.shape
    u,d=score.shape[::-1]
    ix=((np.arange(u)+.5)*w/u+l)*z.shape[1]/W-.5
    iy=((np.arange(d)+.5)*h/d+t)*z.shape[0]/H-.5
    mx,my=np.meshgrid(ix.astype('f'),iy.astype('f'))
    def warp(a):return cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    feat=np.zeros((1,768,768,15),'u1')
    feat[0,:d,:u]=np.dstack([score,an,warp(z[:,:,[1,3,4,5,7,12,13]]),cv2.resize(ok.astype('u1'),(u,d),interpolation=cv2.INTER_AREA),warp(heat)])
    batch=torch.from_numpy(feat).cuda().repeat(6,1,1,1)
    data=make_input(batch[:,:,:,10:],batch)
    def predict(f):
        model=load(Gate(),BASE.parent/f'parallel_fusion/models/gate{f}.pt')
        return model(data).sigmoid()+model(data.flip(3)).sigmoid().flip(2)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        q=sum(predict(f) for f in folds)/(2*len(folds))
    prob=(q*4095).round().short().cpu().numpy().astype('u2')[0,:d,:u]
    high=cv2.resize(sem,(w,h))
    valid=cv2.resize(ok.astype('u1'),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)>0
    roi=base[t:t+h,l:l+w]
    y,x=np.where(((high>=128)!=roi)&valid)
    yes=roi[y,x]
    cp=heat.astype('f')/255
    hp=sample(.7*cp[:,:,0]+.3*cp[:,:,1:].max(2),x+l,y+t,H,W)
    main=.6*yes.astype('f')+.4*hp
    gate=sample(prob,x,y,h,w)/4095
    weight=.16+.46*np.where(yes,1-gate,gate)
    result=base.copy()
    result[y+t,x+l]=(1-weight)*main+weight*(high[y,x].astype('f')/255)>=.5
    return result|small(base)

@torch.inference_mode()
def joint(image,base,centers,fold,old):
    setup()
    centers=np.asarray(centers)
    folds=[fold] if fold else list(range(1,6))
    mat=np.load(BASE.parent/'experiments63/normal_pca.npz')['matrix']
    rgb=read_rgb(image)
    z,v,box=features63(rgb,mat)
    l,t,w,h=box
    pixels=crop_tensor(z,box)
    heat=torch.stack([multi.pred(multi.network(f),pixels) for f in folds]).mean(0)
    heat=(heat*255).round().byte().cpu().numpy()[0,t:t+h,l:l+w]
    heat[~v]=0
    raw=cv2.imdecode(np.fromfile(image,dtype='u1'),1)[:,:,::-1].copy()
    assert base.shape==old.shape==raw.shape[:2]
    l,t,r,b,_=od.box(base.shape,centers)
    sl=np.s_[t:b,l:r]
    optic=od.segment(od.network(),raw,centers)
    excluded=dict(od.removals(base.shape,centers,optic,heat,old[sl]))['BCD']
    combined=adaptive(rgb,z,v,box,folds,base,heat,sl,excluded,pixels,centers)
    l,t,w,h=bb=crop(raw)
    roi=np.s_[t:t+h,l:l+w]
    src=raw[roi]
    sem,an,ok=semantic(src)
    dims=round(768*w/max(w,h)),round(768*h/max(w,h))
    score=cv2.resize(sem,dims,interpolation=cv2.INTER_AREA)
    anatomy=cv2.resize(an,dims,interpolation=cv2.INTER_NEAREST_EXACT)
    previous=edit(src,combined,roi,excluded,sl,folds,fold,z,anatomy,score,mat)
    # The editor uses raw structure labels. The gate was trained with the field mask applied before resizing.
    gate_anatomy=cv2.resize(an*ok,dims,interpolation=cv2.INTER_NEAREST_EXACT)
    result=fuse(base,z,heat,sem,ok,gate_anatomy,score,bb,folds)
    return (result&~(base&~previous))|(previous&~base)

def finish(image,folder):
    base=mask(folder/'stage651_BCD.png')
    info=read(folder/'result.json')
    data=folder/'intermediate/base56'
    upstream=read(data/'summary.json')
    assert digest(image)==info['source']==upstream['source']
    prediction=joint(image,base,upstream['centers'],info['fold'],mask(data/'stable_native.png'))
    target=folder/'lesions.png'
    Image.fromarray(prediction.astype('u1')*255).save(target)
    assert np.array_equal(mask(target),prediction)
    record=dict(version='联合版',arm='C_prior',source=info['source'],fold=info['fold'],pixels=int(prediction.sum()),
        added=int((prediction&~base).sum()),removed=int((base&~prediction).sum()),upstream=info)
    (folder/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    print(target)
