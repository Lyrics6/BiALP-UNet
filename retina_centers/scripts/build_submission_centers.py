"""Create a relocatable submission with three neural checkpoints and all teacher files."""
from pathlib import Path
import csv,hashlib,json,shutil,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'deliverables/双中心_视盘黄斑最佳组合_提交版_v1'
ARCHIVE=ROOT/'deliverables/双中心_视盘黄斑最佳组合_完整提交包_v1.zip'


def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def text(path,value):
    p=TARGET/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')


def copy(src,dst=None):
    src=ROOT/src;dst=TARGET/(dst or src.relative_to(ROOT));dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    else:shutil.copy2(src,dst)


def main():
    assert not ARCHIVE.exists(),'Never overwrite a frozen delivery archive'
    TARGET.mkdir(parents=True,exist_ok=True);assert not (TARGET/'文件清单_SHA256.json').exists(),'Delivery is already frozen'
    summary=json.loads((ROOT/'results/submission_centers_v1/summary.json').read_text(encoding='utf8'))
    assert summary['files']==summary['successful']==413 and summary['failed']==0
    for p in (ROOT/'retina_centers').glob('*.py'):copy(p.relative_to(ROOT))
    for p in ['retina_centers/models/submission_centers_v1','run_submission.py','data/idrid/images','data/idrid/annotations.csv','data/idrid/dataset_info.json']:
        copy(p)
    copy('results/submission_centers_v1','results/teacher_all_413')
    text(Path('retina_centers/__init__.py'),'''"""Frozen coursework submission. Input uint8 BGR, output original-image float x,y."""
from .submission_centers import SubmissionCenterDetector
from .detector import DetectionResult
CenterDetector = SubmissionCenterDetector
_detector = None
def detect_centers(image):
    global _detector
    if _detector is None: _detector = SubmissionCenterDetector()
    return _detector.detect(image)
__all__ = ['SubmissionCenterDetector','CenterDetector','DetectionResult','detect_centers']
''')
    text(Path('retina_centers/__main__.py'),"from run_submission import main\nif __name__ == '__main__': raise SystemExit(main())\n")
    text(Path('requirements.txt'),'numpy>=1.26,<3\nopencv-python>=4.8,<6\ntorch==2.7.1\ntorchvision==0.22.1\n')
    text(Path('DATA_SOURCES.md'),'# 数据来源与署名\n\nIDRiD: Porwal, P. et al., IEEE DataPort, 2018. DOI https://doi.org/10.21227/H25W98 。许可CC BY 4.0，https://creativecommons.org/licenses/by/4.0/ 。原作者说明 https://idrid.grand-challenge.org/Data/ 。原图与人工坐标按教师文件保留，叠加图为添加预测与参考标记的派生可视化。\n')
    od=summary['od'];fv=summary['fovea']
    table=f'''| 中心 | 均值px | 中位px | P90px | 最大px | ≤5%FOV |
|---|---:|---:|---:|---:|---:|
| 视盘 | {od['mean_px']:.3f} | {od['median_px']:.3f} | {od['p90_px']:.3f} | {od['max_px']:.3f} | {100*od['within_5pct_fov']:.2f}%（{od['within_5pct_count']}/413） |
| 黄斑 | {fv['mean_px']:.3f} | {fv['median_px']:.3f} | {fv['p90_px']:.3f} | {fv['max_px']:.3f} | {100*fv['within_5pct_fov']:.2f}%（{fv['within_5pct_count']}/413） |'''
    text(Path('README.md'),f'''# 数字图像处理第二部分：双中心定位提交版

本包固定“原数据继续训练A/B视盘网络＋此前全量RGB黄斑网络”，包含三份权重、可运行代码、教师413个原图文件与原值标注、413张叠加图、逐图坐标、误差统计和组员接口。解压后查看结果无需联网或Python，不需要重训。

## 先看结果

双击 `打开结果.bat`，或打开 `index.html`。详细结果在 `results/teacher_all_413/index.html`。

下面是固定提交版本重新运行全部413个教师图像文件后的标注对照，不是五折统计：

{table}

413个文件中有5组完全相同的图像，实际408张不同图像。所有文件按老师原编号、原人工点分别统计；去重408张的补充统计也在summary.json中。

**评估性质：这些图片参与过视盘组件或黄斑组件的训练池。本表是全量已知图像运行与参考标注对照，不能作为未见图像的独立测试成绩或泛化保证。** 视盘组件只在原83张开发图上训练/继续训练，其余图像的视盘输出有留出性质；黄斑组件的训练池覆盖408张不同图像。不要把本表与此前五折数字混用。

## 运行

已在Python3.12、torch2.7.1、torchvision0.22.1、CPU/CUDA环境验证。新电脑先安装Python及依赖（需要网络）：

```powershell
python -m pip install -r requirements.txt
python run_submission.py --input data/idrid/images/IDRiD_010.jpg --output results/rerun_single --device cpu
python run_submission.py --annotations data/idrid/annotations.csv --output results/rerun_teacher_all
python -m retina_centers --input 你的图像文件夹 --output results/new_images
python verify_delivery.py
python verify_delivery.py --run-example
```

也可双击 `安装依赖.bat`、`运行示例.bat`、`重新运行全量413张.bat`。默认自动选择CUDA或CPU；重跑写入新目录，冻结结果保留。

## 给负责对齐的同学

使用 `results/teacher_all_413/centers_for_alignment.csv`。`od_x,od_y`为视盘预测，`fovea_x,fovea_y`为黄斑预测，均是原图坐标系左上角起算的浮点(x,y)，无需再次缩放。`predictions.csv`还包含人工点、像素/FOV误差和训练池关系；`predictions.jsonl`给出定位细节。

```python
import cv2
from retina_centers import SubmissionCenterDetector
detector = SubmissionCenterDetector(device='cpu')
result = detector.detect(cv2.imread('your_image.jpg'))
od, fovea = result.od_center, result.fovea_center
```

循环多张时复用detector。中文路径可用`retina_centers.detector.read_image`加载。

## 算法

输入彩色BGR图像，RGB等比例缩放并补黑至512×512。三个ResNet18 U-Net均输出黄斑/视盘两通道热图，预测时与水平翻转结果平均。

视盘输出取`od_a.pt`与`od_b.pt`的视盘通道平均，再亚像素峰值解码。两份网络来自原83张训练A/B权重，只用原数据继续训练300次更新，没有加入PALM。

黄斑输出来自`fovea.pt`，即此前在去重408张上拟合的RGB模型。沿用其自身预测视盘作为黄斑位置先验的锚点，强度0.5，随后亚像素解码。导出的新视盘坐标不替换此内部锚点，目的是保持已选黄斑方法的行为不变。

推理只接收图像；人工点只在推理后用于计分，不按图像编号设置例外。兼容输出`od_radius`仅按FOV给出粗尺度，并非视盘分割或真实边界。

## 指标与局限

欧氏误差=`sqrt((pred_x-gt_x)^2+(pred_y-gt_y)^2)`；FOV直径由图像有效视野估计；≤5%FOV表示误差不超过该直径的5%。这条线是项目自定对比指标，课程PPT没有规定。绿色＋为人工点，黄色×为视盘预测，青色×为黄斑预测。

低对比、病变、模糊、强反光和不同拍摄分布仍会产生误差。黄斑误差不能凭低训练拟合数字判断上限。本包是课程数据表现优先的冻结版；兼顾IDRiD与PALM的泛化实验另存，不混入本提交模型。

## 文件与可复核性

`retina_centers/models/submission_centers_v1/config.json`记录三份权重SHA256、方法、先验和训练池ID；`文件清单_SHA256.json`校验全包。移动整个解压目录后仍可运行。教师论文、PPT、PALM原包、Python环境及其他组员模块不放入本包，保留于原工作目录。
''')
    text(Path('index.html'),'<!doctype html><meta charset="utf-8"><title>双中心定位提交版</title><h1>视盘与黄斑中心定位</h1><p><a href="results/teacher_all_413/index.html">打开教师全量413张运行结果</a></p><p><a href="README.md">方法、运行和统计口径说明</a></p><p>单个固定版本的全量标注对照，包含训练池图像，非独立测试或五折成绩。</p>')
    text(Path('presentation/讲解提纲.md'),f'''# 第二部分汇报页内容

## 方法页

任务：彩色眼底图自动定位视盘和黄斑中心，输出原图坐标给对齐模块。
视盘：原83张开发图训练并继续训练的A/B网络热图平均。
黄斑：去重408张训练的RGB网络，保留自身视盘位置约束，强度0.5。
预测：512等比例补边，水平翻转平均，亚像素峰值解码。

## 全量结果页

固定提交版本逐张运行413个教师文件，不使用五折预测替换。

{table}

注意：413文件对应408张不同图像，黄斑训练池覆盖这些图片。上表是全量运行与标注对照，不是独立测试。≤5%FOV是项目自定指标。

## 可视化与接口页

从results/teacher_all_413/overlays选择典型图和最大误差图展示。
绿色＋参考标注，黄色×视盘预测，青色×黄斑预测。
给组员的文件：centers_for_alignment.csv，原图浮点(x,y)。

## 局限页

病变和低对比仍有大误差。课程数据表现与外部泛化分开评价。
本版优先保存教师数据表现；IDRiD＋PALM混合训练及留出验证在另一个实验目录。
''')
    bat='@echo off\nsetlocal\ncd /d "%~dp0"\nset PYTHONUTF8=1\n'
    text(Path('打开结果.bat'),bat+'start "" "index.html"\n')
    text(Path('安装依赖.bat'),bat+'python -m pip install -r requirements.txt\npause\n')
    text(Path('运行示例.bat'),bat+'python run_submission.py --input data/idrid/images/IDRiD_010.jpg --output results/rerun_single\nif errorlevel 1 (pause & exit /b 1)\nstart "" "results\\rerun_single\\index.html"\n')
    text(Path('重新运行全量413张.bat'),bat+'python run_submission.py --annotations data/idrid/annotations.csv --output results/rerun_teacher_all\nif errorlevel 1 (pause & exit /b 1)\nstart "" "results\\rerun_teacher_all\\index.html"\n')
    text(Path('verify_delivery.py'),'''from pathlib import Path
import argparse,csv,hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-example',action='store_true');args=parser.parse_args()
    manifest=json.loads((ROOT/'文件清单_SHA256.json').read_text(encoding='utf8'))
    for name,digest in manifest.items():
        p=ROOT/name
        assert p.is_file() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==digest,name
    rows=list(csv.DictReader((ROOT/'results/teacher_all_413/predictions.csv').open(encoding='utf-8-sig')))
    assert len(rows)==413 and all(r['status']=='ok' for r in rows)
    for r in rows:
        assert (ROOT/'results/teacher_all_413'/r['overlay_path']).is_file()
        for h in ['od','fovea']:
            e=((float(r[h+'_x'])-float(r['gt_'+h+'_x']))**2+(float(r[h+'_y'])-float(r['gt_'+h+'_y']))**2)**.5
            assert abs(e-float(r[h+'_error_px']))<1e-7
    if args.run_example:
        import numpy as np,torch,cv2
        torch.set_num_threads(4);cv2.setNumThreads(2)
        from retina_centers import SubmissionCenterDetector
        from retina_centers.detector import read_image
        r=next(r for r in rows if r['image_id']=='IDRiD_010');result=SubmissionCenterDetector(device='cpu').detect(read_image(ROOT/'data/idrid/images/IDRiD_010.jpg'))
        np.testing.assert_allclose(result.od_center,[float(r['od_x']),float(r['od_y'])],atol=2.)
        np.testing.assert_allclose(result.fovea_center,[float(r['fovea_x']),float(r['fovea_y'])],atol=2.)
    print('Verified',len(manifest),'files,413 prediction errors and overlays; example=',args.run_example)
if __name__=='__main__':main()
''')
    manifest={p.relative_to(TARGET).as_posix():sha(p) for p in sorted(TARGET.rglob('*')) if p.is_file()}
    text(Path('文件清单_SHA256.json'),json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(TARGET.rglob('*')):
            if p.is_file():z.write(p,TARGET.name+'/'+p.relative_to(TARGET).as_posix())
    with zipfile.ZipFile(ARCHIVE) as z:assert z.testzip() is None
    print('Frozen submission',ARCHIVE,'bytes',ARCHIVE.stat().st_size,'files',len(manifest)+1,flush=True)


if __name__=='__main__':main()
