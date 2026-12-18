"""Cases selected only after evaluating all arms."""
from eval531 import *
def gallery():
    cfg=check531()
    fx.prior.init()
    photos={r['image_id']:r for r in cases51()}
    ll=get(OUT/'lesions.json')
    rr=get(OUT/'photos.json')
    tiny=[r for r in ll if r['kind']=='EX' and r['scale']=='tiny' and r['base']==0]
    def best(items,k):
        return max(items,key=lambda r:r['standard_'+k]/r['size'])
    targets=[best([r for r in tiny if r['id']!='DDR_007-7019-400' and not r['standard_flat']],'C'),
        best([r for r in tiny if not r['standard_C'] and r['id']=='DDR_007-7019-400'],'BC'),
        best([r for r in tiny if not r['standard_C'] and not r['standard_BC']],'AC'),
        max([r for r in tiny if not r['standard_AC'] and not r['standard_C'] and not r['standard_BC']],key=lambda r:r['size']),
        max([r for r in rr if r['role']=='round_holdout'],key=lambda r:r['native']['standard']['C']['new_fp'])]
    out=ROOT/'gallery'
    out.mkdir(exist_ok=True)
    cases=[]
    for i,case in enumerate(targets):
        rid=case['id'];photo=photos[rid]
        a,t,gt,labels,f,base=read531(photo,'native')
        masks={}
        for k,z in responses531(t):
            if k not in ('C','BC','AC','ABCD'):continue
            mask=np.zeros_like(base)
            mask.ravel()[t['idx'][z>cfg['cuts']['standard'][k]]]=True
            masks[k]=mask
        if i<4:
            _,ids,_,centers=cv2.connectedComponentsWithStats(np.uint8(labels['EX']))
            j=case['index']
            x,y=centers[j]
            region=(ids==j)&f
            assert region.sum()==case['size']
            for k,m in masks.items():assert int((m&region).sum())==case['standard_'+k]
            caption='中心标注共 '+str(case['size'])+' 像素，覆盖像素数为 '+'、'.join(k+' '+str(case['standard_'+k]) for k in ('C','BC','AC','ABCD'))
        else:
            _,ids,st,centers=cv2.connectedComponentsWithStats(np.uint8(masks['C']))
            x,y=centers[1+np.argmax(st[1:,4])]
            caption='整张图中 C 新增 '+str(int(masks['C'].sum()))+' 个误报像素，展示最大新增区域。'
        radius=round(max(f.shape)*(.025 if i<4 else .043))
        x=int(np.clip(round(x),radius,f.shape[1]-radius))
        y=int(np.clip(round(y),radius,f.shape[0]-radius))
        sl=np.s_[y-radius:y+radius,x-radius:x+radius]
        rgb=rgb531(photo['image_path'])[sl]
        for j,method in enumerate(['raw','truth','base','C','BC','AC','ABCD']):
            z=rgb.copy()
            def mark(m,col):
                q=m[sl]
                z[q]=.22*z[q]+.78*np.array(col)
            if method=='truth':mark(gt,[255,211,52])
            if method not in ['raw','truth']:mark(base,[23,239,216])
            if method in masks:mark(masks[method],[255,71,147])
            Image.fromarray(z).resize((360,360),Image.Resampling.NEAREST).save(out/f'{i}_{j}.png')
        cases.append(dict(id=rid,caption=caption,x=x,y=y,radius=radius))
    save(OUT/'gallery.json',cases)
    print(cases)
if __name__=='__main__':gallery()
