"""Label-free connected-component features. A/B/C are independent switches."""
from cache52 import *
def zones52(a):
    f=a['fov']
    v=(a['vessel_mask']|a['repair_mask'])&f
    near=(cv2.distanceTransform(np.uint8(~v),cv2.DIST_L2,5)<=3)&f
    return dict(vessel=v,repair=a['repair_mask']&f,near=near,fovea=fb.sg.dt.FV,disc=fb.sg.dt.OD,rim=fb.sg.dt.border(f))
def boxes52(img):
    n,ids,stats,centroid=cv2.connectedComponentsWithStats(np.uint8(img),connectivity=8)
    loc=np.nonzero(img)
    return loc,ids[loc]-1,stats[1:]
def make52(a,path,feats,expert,ed,kind):
    f=a['fov']
    z=zones52(a)
    native=kind=='native'
    shape=ed.shape if native else f.shape
    def unroll(v,empty=0):
        m=np.full(f.shape,empty,dtype=v.dtype)
        m[f]=v
        return m
    with Image.open(path) as im:
        W,H0=im.size
        if native:
            rgb=np.asarray(im.convert('RGB'))
        else:
            rgb=np.asarray(im.convert('RGB').transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
    if native:
        index=warp51(np.arange(f.size,dtype=np.int32).reshape(f.shape), (W,H0),a)
        vessel=z['vessel'].ravel()[index]
        u,d,e=[cv2.resize(v.astype('f'),(W,H0),interpolation=cv2.INTER_LINEAR) for v in expert]
        scale=float(np.sqrt(abs(np.linalg.det(a['matrix'][:2,:2]))))
        valid=ed>-32768
    else:
        vessel=z['vessel']
        u,d,e=[unroll(v) for v in expert]
        ed=unroll(ed,-32768)
        valid=f
        scale=1.
    unit=960/max(W,H0)/float(np.sqrt(abs(np.linalg.det(a['matrix'][:2,:2]))))
    green=rgb[:,:,1].copy()
    def local(k):
        size=2*max(1,round(k/scale))+1
        return green.astype('f')-cv2.blur(green,(size,size))
    contrast=local(3)
    base=(ed>804)&valid
    # Restore evidence from the original photo inside a vessel or repaired area only.
    # A dark focus has to be locally darker; a bright focus must agree with the raw-image net.
    proposal=(valid&vessel&~base&(ed>300)&(((d>.425)&(contrast< -3))|((u>.68)&(contrast>4)&(e>.44))))
    wide=local(9)
    points=[]
    for is_extra,v in enumerate((base,proposal)):
        loc,ids,stats=boxes52(v)
        if len(stats)==0:continue
        ix=index[loc] if native else np.ravel_multi_index(loc,f.shape)
        def pick(t):return t.ravel()[ix]
        size=stats[:,4].astype('f8')
        def mean(t):return np.bincount(ids,weights=t,minlength=len(size))/size
        def peak(t):
            out=np.full(len(size),-np.inf)
            np.maximum.at(out,ids,t)
            return out
        y,x=loc
        dx=(x-mean(x)[ids])*scale
        dy=(y-mean(y)[ids])*scale
        vx,vy,cov=mean(dx*dx),mean(dy*dy),mean(dx*dy)
        ecc=np.sqrt((vx-vy)**2+4*cov**2)/(vx+vy+scale**2*.25)
        area=size*scale**2
        vals=dict(area=area,diameter=2*np.sqrt(area/np.pi)*unit,extent=size/(stats[:,2].astype(float)*stats[:,3]),
            elong=ecc,width=stats[:,2]*scale,height=stats[:,3]*scale)
        for k,t in z.items():vals[k]=mean(pick(t))
        vals['central']=mean(pick(z['fovea'])<16)
        for k,t in [('u',u[loc]),('d',d[loc]),('e',e[loc]),('ed',ed[loc]/256.),('green',green[loc]),
             ('red',rgb[:,:,0][loc]),('blue',rgb[:,:,2][loc]),('resid',contrast[loc]),('broad',wide[loc])]:
            vals[k]=mean(t)
            vals[k+'_max']=peak(t)
            vals[k+'_min']=-peak(-t)
        pos=np.full(f.size,-1,np.int32)
        pos[f.ravel()]=np.arange(int(f.sum()))
        ii=pos[ix]
        assert np.all(ii>=0)
        vals['context']=mean(feats[ii,4,4].astype('f'))
        vals['dark_context']=mean(feats[ii,3,4].astype('f'))
        for j,key in enumerate(['global','local']):
            vals[key+'_g']=mean(feats[ii,j,1].astype('f'))
            vals[key+'_abs']=mean(abs(feats[ii,j,1].astype('f')))
        # A: compact, central, low-detail dark response; retain strong bright or dark focal evidence.
        centre=(vals['central']>.45)|((vals['fovea']<24)&(vals['resid']<1)&(vals['ed_max']<4.15))
        support=(vals['d_max']>.54)|((vals['resid_max']>9)&(vals['broad']>4))|(vals['ed_max']>6.0)
        Aflag=centre&~support&(area<430)
        # B: thin vessel-aligned fragments or weak small responses by a vessel boundary.
        fragile=((ecc>.72)&(vals['extent']<.78))|((area<=6)&(vals['ed_max']<3.95))
        Bflag=(vals['near']>.55)&fragile&(vals['d_max']<.57)&(vals['ed_max']<4.8)
        # C: do not suppress a vessel contact corroborated on the pre-fill photo.
        protect=(vals['vessel']>.10)&(((vals['d_max']>.45)&(vals['resid_min']<-3))|((vals['u_max']>.69)&(vals['resid_max']>5)))
        arr=np.stack(list(vals.values()),1).astype('f')
        assert np.isfinite(arr).all()
        points.append((np.ravel_multi_index(loc,shape).astype('i'),ids.astype('i'),arr,
            np.stack([np.full(len(size),is_extra),Aflag,Bflag,protect],1).astype('uint8'),list(vals)))
    if not points:return dict(loc=np.array([],dtype='i'),ids=np.array([],dtype='i'),x=np.empty((0,0),'f'),flags=np.zeros((0,4),'uint8'))
    offset=0;allids=[]
    for _,ids,arr,_,names in points:
        allids.append(ids+offset);offset+=len(arr)
    return dict(loc=np.concatenate([z[0] for z in points]),ids=np.concatenate(allids),x=np.concatenate([z[2] for z in points]),
        flags=np.concatenate([z[3] for z in points]),names=np.array(names))
def extract52(r):
    rid=r['image_id']
    d=C52/rid
    start=time.monotonic()
    while not (d/'cache.json').exists():
        if time.monotonic()-start>900:raise TimeoutError(rid)
        time.sleep(2)
    fp=d/'regions.json'
    sig=dict(code=sha(__file__),input=sha(d/'cache.json'),aligned=sha(C45/rid/'scores.json'))
    if fp.exists():
        assert get(fp)['sig']==sig
        return
    a,_,_=fb.fetch(r)
    x=features45(rid)
    with np.load(d/'experts.npz') as t:experts=[t[k] for k in 'UDE']
    for grid,values,s in [('aligned',frozen45(rid),np.load(C45/rid/'scores.npy')[KEYS45.index('ED')]),
                          ('native',experts,np.load(d/'ed.npy'))]:
        rec=make52(a,r['image_path'],x,values,s,grid)
        np.savez(d/(grid+'.npz'),**rec)
    save(fp,dict(sig=sig,aligned=sha(d/'aligned.npz'),native=sha(d/'native.npz')))
if __name__=='__main__':
    torch.set_num_threads(1)
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(extract52,ordered45()),1):
            if i==1 or i%20==0:print(i,round(time.monotonic()-start,1))
    print('done')
