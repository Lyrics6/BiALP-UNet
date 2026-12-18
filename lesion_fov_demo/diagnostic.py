"""Illustrate the widest gap and independently check mask and pixel usage."""
import json
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont
from threadpoolctl import threadpool_limits
from adaptive import HERE, ROOT, Adaptive, read, data


def figure(a,rec):
    field = a['fov']
    main, _ = ndi.label(field,np.ones((3,3)))
    y,x = np.where(main==np.argmax(np.bincount(main.ravel())[1:])+1)
    box=np.s_[max(y.min()-6,0):y.max()+7,max(x.min()-6,0):x.max()+7]
    canvas=Image.new('RGB',(1500,576),'#101b26')
    pen=ImageDraw.Draw(canvas)
    def put(x,y,s,size=20,bold=False,color='#eff6fb'):
        file='C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc'
        pen.text((x,y),s,fill=color,font=ImageFont.truetype(file,size))
    put(26,16,'同一张图，三种分析范围',30,True)
    put(1470-505,25,'宽范围模型覆盖率最低的开发图   '+rec['id'],18,False,'#b3c8d6')
    outline=field & ~ndi.binary_erosion(field,iterations=2)
    panels=[('基础部分输出',a['rgb'],field,'有效眼底范围'),('当前背景模型',a['rgb'],a['common'],'参与分析的输入区域'),
            ('宽范围 PCA',a['background'],a['wide'],'全局重构范围'),('自适应 PCA',a['background'],a['valid'],'全局与局部联合重构')]
    for j,(name,img,mask,desc) in enumerate(panels):
        if j==2:
            img=a['wide_background']
        m=np.zeros_like(img)
        m[mask]=img[mask]
        m[outline]=[119,199,207]
        start=22+368*j
        crop=Image.fromarray(m[box])
        crop.thumbnail((351,351), Image.Resampling.LANCZOS)
        canvas.paste(crop,(start+(351-crop.width)//2,120+(351-crop.height)//2))
        put(start,75,name,23,True)
        if j:
            pct=float(mask.sum()/field.sum()*100)
            text='>99.99%' if 99.99<pct<100 else f'{pct:.2f}%'
            put(start+245,78,text,20,True,'#89e6d2')
        put(start,477,desc,19,False,'#b3c8d6')
    put(24,530,'青线标出有效视野边界。第二列只显示旧模型能分析的区域，右侧两列是估计的正常背景。百分比表示视野覆盖率。',20)
    canvas.save(HERE/'comparison.png')


def main():
    stats=read(HERE/'coverage.json')
    model=Adaptive()
    rows={r['image_id']:r for r in read(ROOT/'lesion_region_fusion_20261213/protocol.json')['rows']
          if r['role']=='lesion_dev'}
    missing=on_main=0
    for rec in stats['rows']:
        if not rec['no_context']:
            continue
        d=data(rows[rec['id']],('filled','fov'))
        prediction=model.reconstruct(d['filled'],d['fov'])
        labels,_=ndi.label(d['fov'],np.ones((3,3)))
        ignored=d['fov'] & ~prediction['valid']
        assert ignored.sum()==rec['no_context']
        missing+=int(ignored.sum())
        on_main+=int((ignored & (labels==np.argmax(np.bincount(labels.ravel())[1:])+1)).sum())
    rec=min(stats['rows'],key=lambda row: row['wide'])
    with np.load(HERE/'examples/least_covered.npz', allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    assert str(a['image_id'])==rec['id']
    # A single changed sample in the local-only zone cannot explain itself.
    y,x=np.unravel_index(ndi.distance_transform_edt(a['local_only']).argmax(),a['fov'].shape)
    img=a['rgb'].copy()
    img[y,x]=255-img[y,x]
    out=model.reconstruct(img,a['fov'])
    assert a['valid'][y,x] and np.array_equal(out['background'][y,x],a['background'][y,x])
    assert not np.isclose(out['residual'][y,x],a['residual'][y,x])
    a['wide_background']=model.global_model.reconstruct(a['rgb'],a['fov'])[0]
    figure(a,rec)
    result=dict(aligned_valid_pixels=sum(i['fov_pixels'] for i in stats['rows']),
                missing=missing,missing_in_largest_connected_field=on_main,
                largest_component_connectivity=8,example=rec['id'],
                local_probe_yx=[int(y),int(x)],local_self_pixel_held_out=True,
                residual_before=float(a['residual'][y,x]),residual_after=float(out['residual'][y,x]))
    print(result)
    (HERE/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
