"""Deliver the two frozen mixed-source candidates, results and complete provenance."""
from pathlib import Path
import hashlib,json,shutil,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
from balanced_centers_experiment import OUT,WORK,read,sha

TARGET=ROOT/'deliverables/双中心_IDRiD_PALM_兼顾泛化版_v1'
ARCHIVE=ROOT/'deliverables/双中心_IDRiD_PALM_模型与泛化报告_v1.zip'

SOURCES='''# 数据来源与署名

IDRiD：Porwal, P. et al., Indian Diabetic Retinopathy Image Dataset (IDRiD), IEEE DataPort, 2018. DOI https://doi.org/10.21227/H25W98 。数据说明 https://idrid.grand-challenge.org/Data/ 。许可 Creative Commons Attribution 4.0 International，https://creativecommons.org/licenses/by/4.0/ 。本任务教师413个原图文件来自该训练部分；图像原始像素不改动，叠加图是在原图上添加预测/参考标记的派生可视化。

本轮新增官方测试部分使用Zenodo公开镜像 https://doi.org/10.5281/zenodo.17219542 （上传者Tayebeh Kazeminezhad，并非原作者）。下载归档MD5已核验，且其中413张训练图和坐标与教师文件全部一致。原103张测试图排除与教师IDRiD_118完全相同的TEST_064后，102张仅作新测试。

PALM：Open Fundus Photograph Dataset with Pathologic Myopia Recognition and Anatomical Structure Annotation，官方数据DOI https://doi.org/10.6084/m9.figshare.21299148.v1 ，论文 https://arxiv.org/abs/2305.07816 。官方归档按CC0发布，https://creativecommons.org/publicdomain/zero/1.0/ 。本报告保留原始标注定义，视盘中心由分割掩膜前景质心导出，缺失中心标注不计对应头误差。

本包含模型代码、冻结权重、数据来源记录及已标记可视化，不将数据集作者表述为本项目作者。
'''


def text(path,value):
    p=TARGET/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf8')


def copy(src,dst=None):
    src=ROOT/src;dst=TARGET/(dst or src.relative_to(ROOT));dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    else:shutil.copy2(src,dst)


def main():
    assert not ARCHIVE.exists(),'Never overwrite a published package'
    assert (OUT/'verification.json').exists(),'Verify actual predictions before packaging'
    TARGET.mkdir(parents=True,exist_ok=True);assert not (TARGET/'文件清单_SHA256.json').exists()
    for p in (ROOT/'retina_centers').glob('*.py'):copy(p.relative_to(ROOT))
    for source in ['retina_centers/models/balanced_centers_v1','retina_centers/models/external_palm_v1','run_balanced.py']:copy(source)
    for source in ['index.html','benchmark_summary.json','三类图像_误差汇总.csv','balanced_all_predictions.json','frozen_selection.json','before_new_test_lock.json','评估口径.txt','verification.json','overlays','benchmark']:
        copy((OUT/source).relative_to(ROOT),'results/'+source)
    for source in ['protocol.json','bilateral_prior.json','idrid_official_test_audit.json','idrid_download_verified.json']:
        copy((WORK/source).relative_to(ROOT),'provenance/'+source)
    copy((OUT/'validation_summary.json').relative_to(ROOT),'provenance/validation_summary.json')
    for source in ['replay50_a','replay50_b','replay75_a','replay75_b']:
        for name in ['training.json','provenance.json']:copy((WORK/'models'/source/name).relative_to(ROOT),'provenance/'+source+'/'+name)
    copy('work/external_palm_v1/data_audit.json','provenance/PALM数据去重.json')
    copy('work/external_palm_v1/models/mixed_full/provenance.json','provenance/原混合全量模型.json')
    copy('data/idrid/images/IDRiD_010.jpg','examples/example.jpg')
    teacher=read(OUT/'benchmark/teacher413/balanced_predictions.json');example=next(r for r in teacher if r['image_id']=='IDRiD_010')
    text(Path('examples/expected_prediction.json'),json.dumps(example,ensure_ascii=False,indent=2))
    text(Path('retina_centers/__init__.py'),'''from .balanced_centers import BalancedCenterDetector
from .external_centers import ExternalCenterDetector
from .detector import DetectionResult
CenterDetector=BalancedCenterDetector
_detector=None
def detect_centers(image):
    global _detector
    if _detector is None:_detector=BalancedCenterDetector()
    return _detector.detect(image)
__all__=['BalancedCenterDetector','ExternalCenterDetector','CenterDetector','DetectionResult','detect_centers']
''')
    text(Path('retina_centers/__main__.py'),"from run_balanced import main\nif __name__=='__main__':raise SystemExit(main())\n")
    text(Path('requirements.txt'),'numpy>=1.26,<3\nopencv-python>=4.8,<6\ntorch==2.7.1\ntorchvision==0.22.1\n')
    text(Path('DATA_SOURCES.md'),SOURCES)
    summary=read(OUT/'benchmark_summary.json');selection=read(OUT/'frozen_selection.json')
    rows=['| 图像集 | 版本 | 视盘均值px | 黄斑均值px | 视盘≤5%FOV | 黄斑≤5%FOV |','|---|---|---:|---:|---:|---:|']
    names=dict(submission='课程组合提交版',mixed408='原IDRiD408＋PALM混合版',balanced='兼顾版')
    for cohort in ['teacher413','palm_testing','official_idrid_test']:
        for name,value in summary[cohort].items():
            rows.append(f"| {cohort} | {names[name]} | {value['od']['mean_px']:.3f} | {value['fovea']['mean_px']:.3f} | {100*value['od']['within_5pct_fov']:.2f}% | {100*value['fovea']['within_5pct_fov']:.2f}% |")
    table='\n'.join(rows)
    doc=f'''# IDRiD＋PALM：兼顾两类图像的定位模型

本包提供两个可运行版本，默认兼顾版。代码对所有图像使用同一配置，不根据数据集名称、文件名或人工点切换预测。已生成的结果和899张标记图可离线查看。

## 两个版本

- `balanced`（默认）：在原83张IDRiD＋PALM的A/B混合模型基础上，追加300次更新，每批6张IDRiD＋2张PALM；使用左右对称的软位置约束，强度0.25。模型及全局后处理在看新增官方测试预测之前已冻结。两个网络及水平翻转热图平均。
- `mixed`：保留此前IDRiD408＋PALM的单网络混合训练模型，50%/50%采样，固定不加黄斑位置先验。原模型没有重训或改动，作为可运行对照。

## 实际运行结果

{table}

teacher413是老师全部413个图像文件的实际推理与人工点对照，包含训练池图像，不是独立测试或五折拼接。课程组合版和原混合版的黄斑IDRiD训练池覆盖408张不同图像；兼顾版只有原83张IDRiD训练池，所以不能把本表的teacher差值当作公平的泛化比较。

palm_testing是去重后的384个文件，其中视盘有效368张、黄斑有效382张；缺失标注逐头排除。PALM测试图没有训练，但以前的实验已经查看过其成绩，本轮不使用它选型。

official_idrid_test是新增官方测试部分。镜像内413训练图及其标注与老师文件全部一致；原103张测试图中有1张与教师图重复，排除后102张从未训练或参与模型选择。训练、验证、测试文件清单及哈希在provenance目录。

兼顾版在PALM上的两个均值都更低，但在新增IDRiD测试上黄斑均值略高；原混合版在教师全量图像的黄斑均值和最大误差上更低。它们有明确取舍，没有证明一版在所有指标、所有数据分布上都最好。新增测试只用于对照，不据此调整模型或参数。

## 选型规则

只使用未进入83张训练池的325张IDRiD历史验证图与396张PALM验证图。每个中心的平均FOV误差相对其数据域参考值归一化，选择4项里最坏倍率最小的候选，均值作平局判据。比较了原83、原混合83、追加50/50、追加75/25四组网络，以及4种固定后处理。

冻结选择是`{selection['name']}`，最坏相对倍率{selection['worst_ratio']:.4f}。预设探索目标是各项均值不比对应参考差15%以上、≤5%FOV比例不降低超过2个百分点，是否达到：{selection['meets_adequacy']}。这不是课程要求或临床标准，也不是对未知设备和病种的保证。历史IDRiD验证图被多次查看，仍有选择偏差；新增102张结果提供额外证据。患者ID不可用，只能核对图像级去重隔离。

## 使用

双击`打开报告.bat`查看结果，不需要Python或网络。安装依赖后，运行：

```powershell
python -m pip install -r requirements.txt
python run_balanced.py --input examples/example.jpg --output results/rerun_example --device cpu
python run_balanced.py --input 你的图像文件夹 --output results/new_images
python run_balanced.py --variant mixed --input examples/example.jpg --output results/rerun_mixed
python verify_delivery.py --run-example
```

也可双击`运行示例.bat`。已在Python3.12、torch2.7.1、torchvision0.22.1、CPU和CUDA环境验证。输入OpenCV uint8 BGR，输出原图左上角起算的浮点(x,y)。可用`from retina_centers import BalancedCenterDetector, ExternalCenterDetector`集成；批量时复用实例。中文路径用`retina_centers.detector.read_image`。

模型推理不读人工点；标注仅用于报告计分。绿色＋参考标注，黄色×视盘预测，青色×黄斑预测。误差为原图欧氏距离；FOV由有效视野估计。≤5%FOV是项目自定对比指标，非课程指定。跨域图像分辨率不同，比较同一图像集内的版本，跨图像集参考FOV比例。

完整原图未重复放入本模型包，教师原图在课程提交包，PALM及新增官方测试原包保留于工作目录data/external；本包包含一个示例和预生成标记图。未包含Python环境。三份冻结权重及对应配置完整随包，无需重训或联网下载预训练权重。

代码、模型、报告SHA256列于`文件清单_SHA256.json`，`verify_delivery.py`可检查文件及CPU推理。数据署名、许可和来源详见`DATA_SOURCES.md`。
'''
    text(Path('README.md'),doc);text(Path('index.html'),'<!doctype html><meta charset="utf-8"><title>兼顾泛化模型</title><h1>IDRiD与PALM定位模型</h1><p><a href="results/index.html">打开教师全量与两个留出集的对照报告</a></p><p><a href="README.md">模型、运行、数据范围与局限</a></p><p><a href="DATA_SOURCES.md">数据来源和署名</a></p>')
    (ROOT/'docs/兼顾IDRiD与PALM_冻结模型与测试.md').write_text(doc,encoding='utf8')
    bat='@echo off\nsetlocal\ncd /d "%~dp0"\nset PYTHONUTF8=1\n'
    text(Path('打开报告.bat'),bat+'start "" "index.html"\n')
    text(Path('安装依赖.bat'),bat+'python -m pip install -r requirements.txt\npause\n')
    text(Path('运行示例.bat'),bat+'python run_balanced.py --input examples/example.jpg --output results/rerun_example\nif errorlevel 1 (pause & exit /b 1)\nstart "" "results\\rerun_example\\overlays"\n')
    text(Path('verify_delivery.py'),'''from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-example',action='store_true');args=parser.parse_args()
    manifest=json.loads((ROOT/'文件清单_SHA256.json').read_text(encoding='utf8'))
    for name,digest in manifest.items():
        p=ROOT/name;assert p.is_file() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==digest,name
    if args.run_example:
        import torch,cv2,numpy as np
        torch.set_num_threads(4);cv2.setNumThreads(2)
        from retina_centers import BalancedCenterDetector
        from retina_centers.detector import read_image
        result=BalancedCenterDetector(device='cpu').detect(read_image(ROOT/'examples/example.jpg'))
        r=json.loads((ROOT/'examples/expected_prediction.json').read_text(encoding='utf8'))
        np.testing.assert_allclose(result.od_center,[r['od_x'],r['od_y']],atol=2.)
        np.testing.assert_allclose(result.fovea_center,[r['fovea_x'],r['fovea_y']],atol=2.)
    print('Verified',len(manifest),'files; CPU example=',args.run_example)
if __name__=='__main__':main()
''')
    manifest={p.relative_to(TARGET).as_posix():sha(p) for p in sorted(TARGET.rglob('*')) if p.is_file()}
    text(Path('文件清单_SHA256.json'),json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(TARGET.rglob('*')):
            if p.is_file():z.write(p,TARGET.name+'/'+p.relative_to(TARGET).as_posix())
    with zipfile.ZipFile(ARCHIVE) as z:assert z.testzip() is None
    print('Balanced models packaged',ARCHIVE,'bytes',ARCHIVE.stat().st_size,flush=True)


if __name__=='__main__':main()
