"""Visualize prespecified diagnostic examples. Gallery selection cannot change any prediction."""
from evaluate import *
import evaluate
def main():
    init()
    cfg=get(H/'selection.json')
    rows=get(RESULT/'per_photo.json')
    selected=[]
    for group in ['fresh','lesion_confirm']:
        items=[r for r in rows if r['role']==group and r['annotated']]
        items.sort(key=lambda r:r['stats']['fit_all']['dice']-r['stats']['pca']['dice'])
        if group=='fresh':
            selected.extend([('新增验证图中，扩充版相对 PCA 改善最多',items[-1]),('新增验证图中，变化居中',items[len(items)//2]),('新增验证图中，扩充版相对 PCA 下降最多',items[0])])
        else:
            selected.append(('原确认图中，扩充版 Dice 最低',min(items,key=lambda r:r['stats']['fit_all']['dice'])))
    items={r['image_id']:r for r in cohorts()}
    info=[]
    for label,row in selected:
        id=row['id']
        r=items[id]
        a=inputs(r)
        f=a['fov']
        a['fusion']=fusion(a['fit_all'],a['pca'],cfg['weight'])
        y,labels=truth(r,a)
        m=np.zeros_like(f)
        m[f]=y
        folder=H/'gallery'/id
        folder.mkdir(parents=True,exist_ok=True)
        with Image.open(r['image_path']) as im:
            rgb=np.array(im.convert('RGB').transform((1024,762),Image.Transform.AFFINE,
               tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
        rgb[~f]=0
        yy,xx=np.nonzero(f)
        crop=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        Image.fromarray(rgb[crop]).save(folder/'input.png')
        annotated=np.uint8(rgb*.60)
        annotated[m]=[33,236,208]
        Image.fromarray(annotated[crop]).save(folder/'gt.png')
        for key,t in cfg['cutoffs'].items():
            p=np.zeros_like(f)
            p[f]=a[key]>t
            assert int((m&p).sum())==row['stats'][key]['tp']
            img=np.uint8(rgb*.60)
            img[m&~p]=[33,236,208]
            img[p&~m]=[255,117,47]
            img[m&p]=255
            Image.fromarray(img[crop]).save(folder/(key+'.png'))
        info.append(dict(id=id,label=label,scores={k:v['dice'] for k,v in row['stats'].items()}))
    save(H/'gallery/index.json',info)
    misses=[]
    for row in rows:
        if row['role']!='fresh' or not row['stats']['fusion'].get('zero_hit'):continue
        id=row['id']
        a=inputs(items[id])
        f=a['fov']
        y,masks=truth(items[id],a)
        truthmap=np.zeros(f.shape,bool);truthmap[f]=y
        _,components,stats,centroids=cv2.connectedComponentsWithStats(truthmap.astype('uint8'))
        j=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        x0,y0=np.rint(centroids[j]).astype(int)
        top,left=max(0,min(f.shape[0]-128,y0-64)),max(0,min(f.shape[1]-128,x0-64))
        box=np.s_[top:top+128,left:left+128]
        with Image.open(items[id]['image_path']) as im:
            rgb=np.array(im.convert('RGB').transform((1024,762),Image.Transform.AFFINE,
               tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
        folder=H/'gallery'/id
        folder.mkdir(exist_ok=True,parents=True)
        a['fusion']=fusion(a['fit_all'],a['pca'],cfg['weight'])
        Image.fromarray(rgb[box]).save(folder/'crop.png')
        for key in ['pca','fusion']:
            hit=np.zeros(f.shape,bool);hit[f]=a[key]>cfg['cutoffs'][key]
            panel=np.uint8(rgb*.6)
            panel[truthmap]=[33,236,208]
            panel[hit]=[255,117,47]
            panel[hit&truthmap]=255
            Image.fromarray(panel[box]).save(folder/(key+'_crop.png'))
        misses.append(dict(id=id,types='+'.join(k for k,m in masks.items() if m.any()),pixels=int(y.sum()),
                           previous_hits=row['stats']['pca']['tp'],candidates=row['stats']['fusion']['fp']))
    save(H/'gallery/misses.json',misses)
    print(info)
if __name__=='__main__':main()
