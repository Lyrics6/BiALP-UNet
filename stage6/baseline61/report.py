"""Build a local photo-linked report with exact native-resolution error overlays."""
from evaluate import *

def segments(mask):
    flat=mask.ravel()
    changes=np.flatnonzero(flat[1:]!=flat[:-1])+1
    if flat[0]:changes=np.r_[0,changes]
    if flat[-1]:changes=np.r_[changes,flat.size]
    assert len(changes)%2==0 and int((changes[1::2]-changes[0::2]).sum())==int(mask.sum())
    return changes.tolist()

def patches(photo,blocks):
    name=photo['id']
    with Image.open(ROOT/f'TJDR/train/annotation/{name}.png') as im:a=np.array(im)
    dest=H/'runs'/name
    p=binary(dest/'stable_native.png')
    field=binary(dest/'field.png')
    for r in blocks:
        x,y,w,h=(r[k] for k in ['x','y','width','height'])
        code=2 if r['kind']=='HE' else 4
        n,lab,st,_=cv2.connectedComponentsWithStats(np.uint8(a[y:y+h,x:x+w]==code),connectivity=8)
        j,=[i for i in range(1,n) if tuple(st[i])==(0,0,w,h,r['area'])]
        side=min(max(round(max(w,h)*1.55),round(150*max(a.shape)/960)),min(a.shape))
        x0=max(0,min(x+(w-side)//2,a.shape[1]-side))
        y0=max(0,min(y+(h-side)//2,a.shape[0]-side))
        rect=np.s_[y0:y0+side,x0:x0+side]
        core=np.zeros((side,side),bool)
        core[y-y0:y-y0+h,x-x0:x-x0+w]=lab==j
        yes=p[rect]&core
        no=~p[rect]&core&field[rect]
        out=core&~field[rect]
        fp=(a[rect]==0)&p[rect]
        assert int(yes.sum())==r['hit'] and int(out.sum())==r['outside_field']
        assert int(no.sum()+out.sum())==r['miss_px']
        yield dict(**r,num=name[-3:],side=side,left=x0,top=y0,dice=photo['dice'],parts=[segments(t) for t in [yes,no,out,fp]])

def build(preview=False):
    results=[read(f) for f in sorted((H/'eval').glob('TJDR_train_*.json'))]
    allrows=[i['photo'] for i in results]
    allblocks=[b for i in results for b in i['blocks']]
    stats=summary(allrows,allblocks)
    if not preview:
        assert len(allrows)==60 and len(allblocks)==100
        assert read(H/'summary.json')==stats
    data=[]
    for i in results:
        photo=i['photo']
        data.extend(patches(photo,i['blocks']))
    content=(H/'report.template').read_text(encoding='utf-8')
    for key,value in [('METRICS',stats),('PATCHES',data),('PHOTOS',allrows)]:
        content=content.replace('@@'+key+'@@',json.dumps(value,ensure_ascii=False,separators=(',',':')))
    path=H/('preview.html' if preview else 'index.html')
    if preview:content=content.replace('6.1 · TJDR','预览 · 未跑完 · TJDR')
    path.write_text(content,encoding='utf8')
    print(path,len(data),path.stat().st_size)

if __name__=='__main__':build('--preview' in sys.argv)
