"""Sensitivity of the adaptive PCA background to one alignment landmark on teacher 081."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE.parent), str(ROOT/'basic_v6')]
import preprocess as prep
from adaptive import Adaptive


def get_inputs():
    cache = HERE/'reference.npz'
    if not cache.exists():
        from upstream_adapter import Upstream
        d = Upstream(device='cpu').run(ROOT/'retina_centers/data/idrid/images/IDRiD_081.jpg')
        keys = ['normalized', 'filled', 'vessel_mask', 'repair_mask', 'matrix', 'centers', 'fov']
        np.savez_compressed(cache, **{k:d[k] for k in keys})
    with np.load(cache, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def warp(a, m):
    is_mask = a.dtype == bool
    im = Image.fromarray(a.astype('uint8')*255 if is_mask else a)
    out = np.asarray(prep.warp(im, m, im.size, is_mask))
    return out > 0 if is_mask else out


def summary(delta, valid):
    sample = delta[valid]
    return dict(pixels=len(sample), mean=float(sample.mean()), median=float(np.median(sample)),
                p90=float(np.quantile(sample, .90)), maximum=float(sample.max()))


def main():
    a = get_inputs()
    with (ROOT/'retina_centers/data/idrid/annotations.csv').open(encoding='utf-8-sig') as f:
        label = next(x for x in csv.DictReader(f) if x['image_id']=='IDRiD_081')
    manual = np.array([[label['od_x'],label['od_y']],[label['fovea_x'],label['fovea_y']]],float)
    target = np.array(json.loads((ROOT/'basic_v6/reference/config.json').read_text(encoding='utf8'))['canvas_centers_xy'])
    auto = a['centers']
    alt = auto.copy()
    alt[1] = manual[1]
    assert np.allclose(a['matrix'],prep.transform(auto,target))
    new_matrix = prep.transform(alt,target)
    change = new_matrix @ np.linalg.inv(a['matrix'])
    inv = np.linalg.inv(change)
    projected = (a['matrix']@np.r_[manual[1],1])[:2]
    assert np.allclose((change@np.r_[projected,1])[:2],target[1])
    # Hold the entire filled image fixed. Only change its position and scale.
    pic = a['filled']
    fov = a['fov']
    warped = warp(pic,change)
    new_fov = warp(fov,change)
    model = Adaptive()
    first = model.reconstruct(pic, fov)
    second = model.reconstruct(warped,new_fov)
    # Measure both against the same input pixels on the first canvas.
    bg1 = first['background']
    bg2 = warp(second['background'],inv)
    inner = (distance_transform_edt(first['valid'])>5) & warp(distance_transform_edt(second['valid'])>5, inv)
    def rms(x,y):
        return np.sqrt(np.mean((x.astype(float)-y.astype(float))**2,axis=-1))
    score1 = rms(pic,bg1)
    score2 = rms(pic,bg2)
    movement = np.abs(score2-score1)
    # Control for the extra resampling in the alternative path.
    roundtrip = rms(pic,warp(warped,inv))
    y,x = np.indices(fov.shape)
    near = (np.hypot(x-projected[0],y-projected[1])<50)&inner
    result = dict(case='teacher IDRiD_081',auto_xy=auto.tolist(), annotated_xy=manual.tolist(),
        center_errors_original_px=np.linalg.norm(auto-manual,axis=1).tolist(),
        annotated_fovea_in_auto_canvas=projected.tolist(),target_fovea_xy=target[1].tolist(),
        fovea_offset_canvas_px=float(np.linalg.norm(projected-target[1])),
        scale_auto_over_corrected=float(1/np.linalg.norm(change[:2,0])),
        angle_difference_deg=float(abs(np.degrees(np.arctan2(change[1,0],change[0,0])))),
        vessel_percent=float(100*a['vessel_mask'].mean()/fov.mean()),
        repair_percent=float(100*a['repair_mask'].mean()/fov.mean()),
        fovea_shift_only=True, notes='Fixed normalized and filled photo. Manual fovea from teaching labels. Extra resampling in alternative. Compare on common interior, no lesion truth or detection accuracy inferred.')
    for name,region in [('interior',inner),('around_manual_fovea_radius_50',near)]:
        result[name]=dict(background_change=summary(rms(bg1,bg2),region),
                          absolute_residual_change=summary(movement,region),
                          image_resampling_control=summary(roundtrip,region))
    # Descriptive readout at both fixed physical locations on the first canvas.
    result['local_scores'] = {}
    for name, point in [('predicted',target[1]),('annotated',projected)]:
        result['local_scores'][name]={}
        for radius in [5,10,15,20]:
            region=inner & (np.hypot(x-point[0],y-point[1])<=radius)
            result['local_scores'][name][radius]=dict(auto=float(score1[region].mean()),
                changed=float(score2[region].mean()),resampling=float(roundtrip[region].mean()))
    (HERE/'sensitivity.json').write_text(json.dumps(result, indent=2),encoding='utf8')
    print(json.dumps(result, indent=1))
    # Same coordinates, same color scale for both residual panels.
    board=Image.new('RGB',(1350,640),'#101d29')
    draw=ImageDraw.Draw(board)
    def write(x,y,text,sz=20,bold=False,color='#ecf5f8'):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz)
        draw.text((x,y),text,fill=color,font=font)
    write(22,14,'081   同一张眼底图，换一个黄斑对齐点',29,True)
    write(22,62,'视盘坐标、血管填充结果和模型固定。两张差异图已映射回左图坐标，便于比较相同部位。',20)
    yy,xx=np.nonzero(fov)
    side=int(max(np.ptp(yy),np.ptp(xx)))+12
    left=int((xx.max()+xx.min()-side)//2)
    top=int((yy.max()+yy.min()-side)//2)
    def heat(s):
        import cv2
        rgb=cv2.applyColorMap(np.uint8(np.clip(s*255/45,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
        rgb[~inner]=0
        return rgb
    for k,(name,arr) in enumerate([('基础部分输出',pic),('按预测黄斑对齐',heat(score1)),('按人工黄斑对齐',heat(score2))]):
        start=22+442*k
        write(start,105,name,22,True)
        thumb=Image.fromarray(arr[top:top+side,left:left+side]).resize((420,420),Image.Resampling.BILINEAR)
        board.paste(thumb,(start,145))
        for point,color in [(target[1],'#28dfff'),(projected,'#79ff90')]:
            cx,cy=(point-[left,top])*420/side+[start,145]
            draw.ellipse((cx-7,cy-7,cx+7,cy+7),outline=color,width=3)
    write(22,585,'蓝圈为预测黄斑，绿圈为人工黄斑。右侧两图越亮，输入与估计背景相差越大，不能直接判定为病灶。',20)
    board.save(HERE/'comparison.png')


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
