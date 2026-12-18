"""Generate matching scientific crops for review, independent of threshold selection."""
from tiny44 import *
from regions44 import native44
def draw44():
    fx.prior.init()
    torch.set_num_threads(1)
    net=model('cuda')
    cfg=get(R44/'selection.json')
    key=cfg['primary']
    items=[r for r in get(R44/'micro_per_photo.json') if r['role']=='fresh']
    hits=sorted(items,key=lambda r:-r['matched'][key]['covered25'])
    misses=sorted(items,key=lambda r:r['matched'][key]['any_hit']-r['n'])
    normal=max((r for r in get(R44/'regions.json')['rows'] if r['role']=='round_holdout'),key=lambda r:r['matched']['extra_pixels'])
    cases={r['image_id']:r for r in sets44()[1]}
    gallery=[]
    for i,(r,goal) in enumerate([(hits[0],'hit'),(hits[1],'hit'),(misses[0],'miss'),(normal,'normal')]):
        rid=r['id']
        row=cases[rid]
        shape,base,f=native44(row,net)
        extra=(cv2.resize(maps44(rid)[key],shape,interpolation=cv2.INTER_LINEAR)>cfg['cuts']['matched'][key])&~base&f
        tiny=np.zeros_like(base)
        if goal!='normal':
            loc,objs,_=raw44(row)
            tiny[loc]=True
            cnt=np.bincount(objs)
            t=np.bincount(objs[extra[loc]],minlength=len(cnt))
            assert t.astype(bool).sum()==r['matched'][key]['any_hit']
            obj=(np.argmax(t) if goal=='hit' else np.argmax(cnt*(t==0)))
            assert cnt[obj]>0
            y,x=[round(v[objs==obj].mean()) for v in loc]
            detail=dict(covered=int(t[obj]),size=int(cnt[obj]))
        else:
            assert extra.any()
            _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(extra))
            x,y=np.rint(centers[1+np.argmax(stats[1:,4])]).astype(int)
            detail=dict(area=int(extra.sum()))
        radius=round(80*max(shape)/2560)
        crop=np.s_[max(0,y-radius):y+radius,max(0,x-radius):x+radius]
        with Image.open(row['image_path']) as im:rgb=np.asarray(im.convert('RGB'))[crop]
        def overlay(layers):
            op=rgb.copy()
            for mask,color in layers:
                m=mask[crop]
                op[m]=.25*op[m]+.75*np.array(color)
            return op
        orig=(base,[0,222,246])
        grid=[rgb,overlay([(tiny,[255,215,30])]),overlay([orig]),overlay([orig,(extra,[255,65,160])])]
        d=D44/'gallery'
        d.mkdir(exist_ok=True)
        for j,z in enumerate(grid):
            Image.fromarray(z).resize((336,336),Image.Resampling.NEAREST).save(d/f'{i}_{j}.png')
        gallery.append(dict(id=rid,x=int(x),y=int(y),goal=goal,**detail))
    save(R44/'gallery.json',gallery)
if __name__=='__main__':draw44()
