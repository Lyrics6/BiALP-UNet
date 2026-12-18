"""Post-hoc descriptive difficulty checks. Never reads/writes any model."""
from eval_final import *
from scipy.stats import spearmanr
from statistics import median
Q=H/'supplement'
Q.mkdir(exist_ok=True)
def export(name,data):
    with (Q/name).open('w',encoding='utf-8-sig',newline='') as dest:
        w=csv.DictWriter(dest,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def main():
    scores={r['id']:r for r in readcsv(P/'photos.csv')}
    lesions=readcsv(P/'components.csv')
    clarity=[];les=[]
    for group,r in cases():
        if group not in ['ddr','IDRiD','review']:continue
        name=r['image_id']
        parts=[item for item in lesions if item['id']==name and item['kind'] in ['HE','SE'] and float(item['diameter960'])>20]
        if not parts and group!='ddr':continue
        with Image.open(r['image_path']) as im:g=np.array(im.convert('RGB').getchannel('G'))
        scale=max(g.shape)/960
        if group=='ddr':
            z=cv2.resize(g,(round(g.shape[1]/scale),round(g.shape[0]/scale)),interpolation=cv2.INTER_AREA)
            ok=cv2.erode(np.uint8(z>20),np.ones((25,25),np.uint8))>0
            # A relative sharpness proxy, not expert image grading.
            val=float(cv2.Laplacian(cv2.GaussianBlur(z,(3,3),.8),cv2.CV_32F)[ok].var())
            clarity.append(dict(id=name,sharpness=val,dice=float(scores[name]['dice']),recall=float(scores[name]['recall'])))
        if not parts:continue
        y,masks=truth(r,g.shape)
        for k in ['HE','SE']:
            objs=[e for e in parts if e['kind']==k]
            if not objs:continue
            n,lab,stats,_=cv2.connectedComponentsWithStats(np.uint8(masks[k]),connectivity=8)
            for e in objs:
                j=int(e['index']);x,t,w,h,a=map(int,stats[j])
                assert a==int(e['area'])
                pad=round(scale*14)
                crop=np.s_[max(0,t-pad):t+h+pad,max(0,x-pad):x+w+pad]
                core=lab[crop]==j
                dist=cv2.distanceTransform(np.uint8(~core),cv2.DIST_L2,5)
                ring=(dist>=3*scale)&(dist<=12*scale)&(~y[crop])&(g[crop]>20)
                if ring.sum()<100:continue
                delta=float(np.median(g[crop][ring]))-float(np.median(g[crop][core]))
                les.append(dict(group=group,id=name,kind=k,index=j,diameter=float(e['diameter960']),area=a,hit=int(e['hit']),abs_green_diff=abs(delta),ring_minus_core=delta))
            del lab
    clarity.sort(key=lambda r:r['sharpness'])
    assert len(clarity)==20
    export('clarity.csv',clarity);export('contrast.csv',les)
    print('sharpness',[(len(t),mean(t,'dice'),mean(t,'recall')) for t in [clarity[:5],clarity[5:]]])
    print('rank',spearmanr([r['sharpness'] for r in clarity],[r['dice'] for r in clarity]))
    result=[]
    for g in ['review','ddr','IDRiD']:
        for k in ['HE','SE']:
            for size in ['20-50','>50']:
                a=[r for r in les if r['group']==g and r['kind']==k and (r['diameter']>50)==(size=='>50')]
                if not a:continue
                cut=median(e['abs_green_diff'] for e in a)
                for label,sub in [('lower',[e for e in a if e['abs_green_diff']<=cut]),('higher',[e for e in a if e['abs_green_diff']>cut])]:
                    if not sub:continue
                    result.append(dict(group=g,kind=k,size=size,cut=cut,contrast=label,n=len(sub),photos=len(set(e['id'] for e in sub)),coverage=sum(e['hit'] for e in sub)/sum(e['area'] for e in sub),missed=sum(e['hit']==0 for e in sub)))
    export('contrast_summary.csv',result)
if __name__=='__main__':main()
