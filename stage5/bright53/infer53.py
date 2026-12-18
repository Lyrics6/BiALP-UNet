"""Frozen 5.2 balanced + independent bright evidence. No mask labels used here."""
from fit53 import *
ARMS53=[s+c for s in ['A','B','AB'] for c in ['','C','D','CD']]
ALL53=['base']+ARMS53
CUTS53=np.arange(100,1001,dtype=np.int32)
def protocol53():
    check52()
    cfg=dict(train=sha(D53/'train.json'),fit=sha(D53/'fit53.py'),infer=sha(__file__),network=sha(D44/'infer44.py'),
        base=sha(R52/'selection.json'),logic=sha(D52/'eval52.py'),base_arm='balanced',arms=ARMS53,
        budget=.00030,strict=.00010,
        design='A white top-hat and local contrast. B EX/SE specialist. C soft disc and glare discount. D positive PCA residual support. Additions only. Per-arm limits average added false positive fraction on 80 development images on each grid. Primary: highest combined mean Dice among arms at standard budget, require no development Dice loss and select for tiny EX covered25 among arms within .005 of best mean Dice. Also report strict and max development Dice cuts. The 44/40/32 groups remain untouched for threshold selection.')
    lock(D53/'design.json',cfg)
    return cfg
def load53(device):
    assert get(M53/'recipe.json')['code']==sha(D53/'fit53.py')
    assert get(M53/'done.json')['model']==sha(M53/'net.pt')
    model=Local44()
    model.load_state_dict(torch.load(M53/'net.pt',map_location='cpu',weights_only=True))
    return model.eval().to(device,memory_format=torch.channels_last)
def layers53(a,x,valid,feats,shape,p):
    h,w=valid.shape
    W,H0=shape
    f=a['fov']
    M=a['matrix']@np.diag([W/w,H0/h,1.])
    def lift(v):
        return np.asarray(Image.fromarray(v.astype('f')).transform((w,h),Image.Transform.AFFINE,tuple(M[:2].ravel()),resample=Image.Resampling.BILINEAR))
    green=cv2.GaussianBlur(x[:,:,1],(5,5),.8)
    def white(n):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
        return cv2.morphologyEx(green,cv2.MORPH_TOPHAT,kernel).astype('f')
    # A high-resolution response to local increases on two scales.
    local=np.maximum(0.,(128.-x[:,:,3].astype('f'))/6)
    strength=.40*white(9)+.32*white(23)+.28*local
    A=strength/(strength+28.)
    # C weakens support in the optic-disc center and on saturated, nearly white reflections.
    disc=lift(np.exp(-.5*(fb.sg.dt.OD/32)**2))
    glare=np.clip((x[:,:,1].astype('f')-185)/55,0,1)*np.clip((x[:,:,2].astype('f')-110)/70,0,1)
    C=(1-.68*disc)*(1-.65*glare)
    # D uses the positive signed green deviations of separate PCA estimates.
    local_g=feats[:,1,1].astype('f')*20
    glob_g=feats[:,0,1].astype('f')*20
    evidence=np.zeros(f.shape,'f')
    evidence[f]=np.clip((.76*local_g+.24*glob_g-1)/17,0,1)
    D=.73+.27*lift(evidence)
    B=np.rint(np.clip(p,0,1)*65535).astype('f')/65535.
    return dict(A=A*valid,B=B*valid,C=C,D=D)
def resize53(layers,a,shape,g):
    if g=='native':return {k:cv2.resize(v,shape,interpolation=cv2.INTER_LINEAR) for k,v in layers.items()}
    out={}
    for k,v in layers.items():
        h,w=v.shape
        out[k]=map_to_field(v,(w,h,0,0),shape,a['matrix'],a['fov'])
    return out
def sparse53(vals,field,base,g):
    support=np.maximum(vals['A'],vals['B'])>.099
    if g=='aligned':
        flat=np.flatnonzero(field)
        idx=flat[np.flatnonzero(support&~base[field])]
        loc=np.flatnonzero(support&~base[field])
    else:
        idx=np.flatnonzero(support&field&~base)
        loc=idx
    return idx.astype('i'),{k:v.ravel()[loc] for k,v in vals.items()}
def responses53(t):
    a,b=t['A'],t['B']
    for stem,core in [('A',a),('B',b),('AB',b*(.72+.28*a)+.10*a*(1-b))]:
        for tail,scale in [('',1.),('C',t['C']),('D',t['D']),('CD',t['C']*t['D'])]:
            yield stem+tail,np.rint(core*scale*1000).astype('int16')
def balanced53(r,g,cfg):
    rid=r['image_id']
    t=read52(rid,g)
    suffix='_oof.npy' if r['role']=='lesion_dev' else '_prob.npy'
    prob=np.load(C52/rid/(g+suffix))
    keep=choose52(t,prob,'balanced',cfg)
    if g=='native':
        with Image.open(r['image_path']) as im:shape=im.size[::-1]
    else:shape=field44(rid)['fov'].shape
    return full52(shape,t,keep)
def process53(r,net,cfg):
    rid=r['image_id']
    d=C53/rid
    src=D44/'cache'/rid
    meta=get(src/'info.json')
    assert meta['source']==r['sha256'] and meta['code']==sha(D44/'spots44.py')
    sig=dict(source=r['sha256'],network=sha(M53/'net.pt'),design=sha(D53/'design.json'),features=sha(C45/rid/'stamp.json'))
    if (d/'ready.json').exists():
        rec=get(d/'ready.json')
        assert rec['sig']==sig and all(sha(d/(g+'.npz'))==rec[g] for g in GRIDS)
        return
    d.mkdir(exist_ok=True,parents=True)
    a=field44(rid)
    x=np.load(src/'x.npy')
    valid=np.load(src/'score.npy')!=255
    shape=tuple(meta['shape'])
    p=predict44(net,x,'cuda')
    assert np.isfinite(p).all()
    layers=layers53(a,x,valid,features45(rid),shape,p)
    del x,p
    rec=dict(sig=sig)
    for g in GRIDS:
        base=balanced53(r,g,cfg)
        f=a['fov'] if g=='aligned' else raw_fov45(a,shape)
        idx,v=sparse53(resize53(layers,a,shape,g),f,base,g)
        assert all(np.isfinite(x).all() for x in v.values())
        np.savez(d/(g+'.npz'),idx=idx,base=np.flatnonzero(base).astype('i'),**v)
        rec[g]=sha(d/(g+'.npz'))
        rec[g+'_n']=len(idx)
    save(d/'ready.json',rec)
if __name__=='__main__':
    torch.set_num_threads(2)
    protocol53()
    net=load53('cuda')
    cfg=check52()
    start=time.monotonic()
    for i,r in enumerate(ordered45(),1):
        process53(r,net,cfg)
        if i==1 or i%20==0:print(i,r['role'],round(time.monotonic()-start,1))
    print('done')
