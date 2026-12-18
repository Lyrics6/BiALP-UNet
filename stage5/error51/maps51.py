"""Display aligned error locations, and compare raw pixels with their labels and ED overlays."""
from summary51 import *
IM=D51/'gallery'
def errors51(r):
    a,y,labels,_,s=read45(r)
    f=a['fov']
    v=s[KEYS45.index('ED')]>804
    def grid(v):
        m=np.zeros_like(f)
        m[f]=v
        return m
    return np.stack([f,grid(v&~y),grid(y&~v)])
def atlas51():
    fx.prior.init()
    IM.mkdir(exist_ok=True)
    cases=cases51()
    meta={}
    for ix,group in enumerate(['round_holdout','DDR']):
        rr=subset51([dict(r,id=r['image_id']) for r in cases],group)
        sums=np.zeros((3,762,1024),'f')
        with ThreadPoolExecutor(3) as pool:
            for z in pool.map(errors51,rr):sums+=z
        smooth=lambda x:cv2.GaussianBlur(x,(0,0),9)
        coverage=smooth(sums[0])
        visible=coverage>=len(rr)*.25
        for idx,name in [(1,'normal_fp')] if not ix else [(1,'ddr_fp'),(2,'ddr_fn')]:
            # Fraction of visible pixels in this neighborhood, not a conditional miss probability.
            rate=smooth(sums[idx])/np.maximum(coverage,1)
            cap=float(rate[visible].max())
            im=cv2.applyColorMap(np.uint8(np.rint(255*np.sqrt(np.clip(rate/cap,0,1)))),cv2.COLORMAP_INFERNO)
            im[~visible]=(31,26,18)
            for j,pt in enumerate(fb.sg.dt.TARGET):
                point=tuple(np.rint(pt).astype(int))
                cv2.circle(im,point,45,(255,245,200),1,cv2.LINE_AA)
                cv2.putText(im,['OD','M'][j],(point[0]-10,point[1]-52),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            Image.fromarray(im[90:680,177:899,::-1]).save(IM/(name+'.png'))
            meta[name]=dict(max_rate=cap,count=int(sums[idx].sum()),photos=len(rr))
    save(R51/'atlas.json',meta)
def review51():
    fx.prior.init()
    photos=get(R51/'photos.json')
    lesions=get(R51/'lesions.json')
    preds=get(R51/'predictions.json')
    cases={r['image_id']:r for r in cases51()}
    gallery=[]
    for i,(kind,goal) in enumerate([('prediction','macula'),('prediction','near'),('HE','big'),('SE','big'),('EX','tiny'),('MA','tiny')]):
        if kind=='prediction':
            z=max((q for q in preds if q['role']=='round_holdout' and q['zone']==goal),key=lambda x:x['visible'])
        elif goal=='tiny':
            candidates=[q for q in lesions if q['kind']==kind and q['scale']=='tiny' and q['zero']]
            common=Counter(q['id'] for q in candidates).most_common(1)[0][0]
            group=[q for q in candidates if q['id']==common]
            def crowd(q):
                return sum((z['x']-q['x'])**2+(z['y']-q['y'])**2<=60**2 for z in group)
            z=max(group,key=crowd)
        else:
            z=max((q for q in lesions if q['kind']==kind),key=lambda q:(q['visible']-q['hit'])/max(get(D44/'cache'/q['id']/'info.json')['shape'])**2)
        rid=z['id']
        r=cases[rid]
        a=field44(rid)
        with Image.open(N51/(rid+'.png')) as im:pred=np.asarray(im)>0
        h,w=pred.shape
        f=raw_fov45(a,(w,h))
        truth=np.zeros_like(pred)
        target=np.zeros_like(pred)
        if kind!='prediction':
            for k,t in masks51(r):
                truth|=t
                if k==kind:target=t&f
            truth&=f
        else:target=pred
        r0=min(round(min(h,w)*.3),max(round(max(w,h)*(0.026 if goal=='tiny' else .055)),round(max(z['w'],z['h'])*.67)))
        cx=int(np.clip(z['x']+z['w']//2,r0,w-r0))
        cy=int(np.clip(z['y']+z['h']//2,r0,h-r0))
        crop=np.s_[cy-r0:cy+r0,cx-r0:cx+r0]
        with Image.open(r['image_path']) as im:rgb=np.asarray(im.convert('RGB'))[crop]
        def show(layers):
            out=rgb.copy()
            for m,color in layers:
                t=m[crop]
                out[t]=.22*out[t]+.78*np.array(color)
            return out
        panels=[rgb,show([(truth,[255,211,48])]),show([(pred,[32,229,213])]),
                show([(pred&truth,[32,229,213]),(pred&~truth,[255,64,136]),(truth&~pred,[249,214,42])])]
        for j,out in enumerate(panels):
            Image.fromarray(out).resize((360,360),Image.Resampling.NEAREST if out.shape[0]<360 else Image.Resampling.LANCZOS).save(IM/f'{i}_{j}.png')
        gallery.append(dict(id=rid,role=r['role'],kind=kind,goal=goal,xy=[cx,cy],radius=r0,index=z['index'],
                pixels=int(target[crop].sum()),fp=int((pred&~truth)[crop].sum()),fn=int((truth&~pred)[crop].sum())))
    save(R51/'gallery.json',gallery)
    print(gallery)
if __name__=='__main__':atlas51();review51()
