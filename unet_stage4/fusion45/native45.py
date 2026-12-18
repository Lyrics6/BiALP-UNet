"""Original-pixel audit. At native centers resample context, but read central neural scores directly."""
from score45 import *
from tiny44 import raw44
from regions44 import native44
CHECK45=['UD','GLUD','ED','GLED']
def raw_maps45(r,gate):
    rid=r['image_id']
    a,info,shape,ctx,s=readcase(r)
    pred,_=combine(ctx,s,estimate(gate,ctx,s,'cuda'))
    w,h,l,b=info
    return shape,(pred['raw'][b:b+h,l:l+w],maps44(rid)['soft'],pred['ABC'][b:b+h,l:l+w])
def raw_fov45(a,shape):
    return np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(shape,Image.Transform.AFFINE,
          tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
def selected45(nets,keys):
    ids=[KEYS45.index(k) for k in keys]
    import copy
    out=[]
    for src in nets:
        net=copy.deepcopy(src)
        net.mask=net.mask[ids]
        for bank in [net.w,net.b]:
            for j,b in enumerate(bank):bank[j]=nn.Parameter(b[ids],requires_grad=False)
        out.append(net)
    return out
def query45(a,x,values,shape,loc,nets,device):
    # Pixel centers (j+0.5,i+0.5) follow the same PIL affine convention as map_to_field.
    f=a['fov']
    H0,W0=f.shape
    W,Y=shape
    m=torch.tensor(a['matrix'][:2],device=device,dtype=torch.float32)
    tensor=torch.zeros((H0,W0,40),dtype=torch.float32,device=device)
    tensor[torch.as_tensor(f,device=device)]=torch.as_tensor(x,device=device).reshape(-1,40).float()
    tensor=tensor.permute(2,0,1)[None].contiguous()
    coords=torch.from_numpy(np.stack([loc[1],loc[0]],1).astype('f')).to(device)
    raw=[torch.as_tensor(np.ascontiguousarray(z),device=device)[None,None] for z in values]
    def at(im,pos):
        return F.grid_sample(im,pos[None,None],mode='bilinear',padding_mode='border',align_corners=False)[0,:,0].T
    src=torch.tensor([W,Y],device=device)
    dst=torch.tensor([W0,H0],device=device)
    out=[]
    for pts in coords.split(32768):
        pos=pts+.5
        grid=(pos@m[:,:2].T+m[:,2])*2/dst-1
        xx=at(tensor,grid).reshape(-1,5,8)
        points=pos*2/src-1
        for j,z in enumerate(raw,2):
            t=at(z,points)[:,0]
            xx[:,j,0]=1.5*t
            xx[:,j,1]=1.5*t*t
        xx=xx.half()
        logits=sum(n(xx) for n in nets)/len(nets)
        out.append((logits*QUANT45).round().clamp(-32767,32767).short())
    return torch.cat(out,1).cpu().numpy()
@torch.inference_mode()
def dense45(a,x,values,shape,nets,keys,cfg,device):
    f=raw_fov45(a,shape)
    loc=np.nonzero(f)
    z=query45(a,x,values,shape,loc,nets,device)
    masks={}
    for k,v in zip(keys,z,strict=True):
        pred=masks[k]=np.zeros_like(f)
        pred[loc]=v>cfg['cuts'][k]
    return masks
def components45(v):return int(cv2.connectedComponents(np.uint8(v))[0]-1)
@torch.no_grad()
def check45(r,cfg,nets,gate,tiny):
    rid=r['image_id']
    a=field44(rid)
    x=features45(rid)
    shape,values=raw_maps45(r,gate)
    f=raw_fov45(a,shape)
    base=(cv2.resize(values[2],shape)>.675)&f
    d=cv2.resize(values[1],shape)
    refs=dict(base=base,standard=base|((d>.518)&f),strict=base|((d>.575)&f))
    row=dict(id=rid,role=r['role'],stats={})
    if tiny:
        loc,objs,_=raw44(r)
        scores=query45(a,x,values,shape,loc,nets,'cuda')
        size=np.bincount(objs)
        valid=size>0
        row['n']=int(valid.sum())
        row['pixels']=len(objs)
        masks={k:v[loc] for k,v in refs.items()}
        masks.update({k:z>cfg['cuts'][k] for k,z in zip(KEYS45,scores,strict=True)})
        for k,v in masks.items():
            count=np.bincount(objs[v],minlength=len(size))
            row['stats'][k]=dict(any_hit=int((count>0).sum()),covered25=int((count[valid]>=size[valid]*.25).sum()),pixels=int(v.sum()))
        assert row['stats']['base']['any_hit']==0
    else:
        pred=dense45(a,x,values,shape,nets,CHECK45,cfg,'cuda')
        for k,v in {**refs,**pred}.items():
            row['stats'][k]=dict(components=components45(v),extra=components45(v&~base),area=float(v.sum()/f.sum()))
    return row
def audit45():
    fx.prior.init()
    torch.set_num_threads(2)
    cfg=get(R45/'selection.json')
    prior={r['id']:r for r in get(R44/'micro_per_photo.json')}
    old={r['id']:r for r in get(R44/'regions.json')['rows']}
    nets=[load45(j,'cuda') for j in range(4)]
    subset=selected45(nets,CHECK45)
    gate=model('cuda')
    start=time.monotonic()
    for tiny in [True,False]:
        rows=[]
        for r in ordered45():
            rid=r['image_id']
            if not (rid in prior if tiny else r['role']=='round_holdout'):continue
            z=check45(r,cfg,nets if tiny else subset,gate,tiny)
            if tiny:
                assert z['n']==prior[rid]['n'] and z['stats']['standard']==prior[rid]['matched']['soft'] and z['stats']['strict']==prior[rid]['tight']['soft']
            else:
                assert z['stats']['standard']['extra']==old[rid]['matched']['components'] and z['stats']['strict']['extra']==old[rid]['tight']['components']
            rows.append(z)
            if len(rows)%10==0:print(tiny,len(rows),round(time.monotonic()-start,1))
        assert len(rows)==(65 if tiny else 32)
        out={}
        for k in rows[0]['stats']:
            out[k]={m:(int(sum(z['stats'][k][m] for z in rows)) if tiny else float(np.mean([z['stats'][k][m] for z in rows]))) for m in rows[0]['stats'][k]}
            if k in REF45+CHECK45:print(k,out[k])
        save(R45/('micro.json' if tiny else 'normal.json'),dict(code=sha(__file__),summary=out,rows=rows))
if __name__=='__main__':audit45()
