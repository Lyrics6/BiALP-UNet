"""Assemble a portable coursework handoff; keep development sources untouched."""
import argparse
import csv
import hashlib
import html
import json
import shutil
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit

SOURCE=Path(__file__).resolve().parents[1]
PACKAGE=SOURCE.parent/'deliverables'/'第二部分_视盘与黄斑中心检测_123交付版'
ARCHIVE=SOURCE.parent/'第二部分_视盘与黄斑中心检测_123_完整交付包.zip'


def read_csv(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def text(path,content):
    path=PACKAGE/path;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content,encoding='utf-8',newline='')


def copy(relative):
    src=SOURCE/relative;dst=PACKAGE/relative;dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    else:shutil.copy2(src,dst)


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ['src','href'])


def portable(value):
    if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
    if isinstance(value,list):return [portable(v) for v in value]
    if isinstance(value,str):
        normalized=value.replace('\\','/')
        prefix=SOURCE.as_posix()+'/'
        if normalized.startswith(prefix):return normalized[len(prefix):]
    return value


def prepare():
    if PACKAGE.exists():raise FileExistsError(f'Will not overwrite an existing handoff: {PACKAGE}')
    PACKAGE.mkdir(parents=True)
    for relative in ['retina_centers','tests','requirements.txt','requirements-dev.txt',
                     'data/idrid/annotations.csv','data/idrid/dataset_info.json','data/idrid/images',
                     'results/development_123','results/validation_123','results/combination_123','results/comparison_123']:
        copy(relative)
    # Include the baseline numerical records used by the comparison/reproduction
    # scripts. Only old overlays linked by the paired report are needed.
    for folder in ['development_v3','development_v4','development_v5','validation_v4','validation_v5']:
        for filename in ['predictions.csv','summary.json']:copy(f'results/{folder}/{filename}')
    parser=Links();parser.feed((PACKAGE/'results/comparison_123/index.html').read_text(encoding='utf8'))
    for link in set(parser.links):
        if link.startswith('../validation_v5/overlays/'):copy('results/'+link[3:])
    for filename in ['check_triple_combination.py','report_triple_combination.py','compare_results.py']:
        copy('scripts/'+filename)
    (PACKAGE/'docs').mkdir(exist_ok=True)
    shutil.copy2(SOURCE/'docs/handoff_123.md',PACKAGE/'docs/开发过程记录.md')
    # Move-sensitive paths in exported records refer to the package root.
    for p in (PACKAGE/'results').rglob('*.csv'):
        rows=read_csv(p)
        for r in rows:
            for k in r:r[k]=portable(r[k])
        write_csv(p,rows)
    for p in (PACKAGE/'results').rglob('*.json'):
        p.write_text(json.dumps(portable(json.loads(p.read_text(encoding='utf8'))),ensure_ascii=False,indent=2),encoding='utf8')
    for p in (PACKAGE/'results').rglob('*.jsonl'):
        p.write_text(''.join(json.dumps(portable(json.loads(line)),ensure_ascii=False,allow_nan=False)+'\n' for line in p.read_text(encoding='utf8').splitlines()),encoding='utf8')
    rows=[];payloads=[]
    for split in ['development','validation']:
        for r in read_csv(PACKAGE/f'results/{split}_123/predictions.csv'):
            r.update(split=split,fovea_method='triple',overlay_path=f'{split}_123/'+r['overlay_path']);rows.append(r)
        for line in (PACKAGE/f'results/{split}_123/predictions.jsonl').read_text(encoding='utf8').splitlines():
            r=json.loads(line);r['split']=split;payloads.append(r)
    rows.sort(key=lambda r:r['image_id']);payloads.sort(key=lambda r:r['image_id'])
    assert len(rows)==len(payloads)==413 and len({r['image_id'] for r in rows})==413
    write_csv(PACKAGE/'results/centers_all_413_123.csv',rows)
    (PACKAGE/'results/centers_all_413_123.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in payloads),encoding='utf8')
    fields=['image_id','split','image_path','width','height','od_x','od_y','fovea_x','fovea_y']
    write_csv(PACKAGE/'results/centers_for_alignment_123.csv',[{k:r[k] for k in fields} for r in rows])
    summaries={split:json.loads((PACKAGE/f'results/{split}_123/summary.json').read_text(encoding='utf8')) for split in ['development','validation']}
    text(Path('results/summary_123.json'),json.dumps(summaries,ensure_ascii=False,indent=2))
    write_docs(rows,summaries)
    print('Prepared portable handoff:',PACKAGE,flush=True)


def write_docs(rows,summaries):
    text(Path('README.md'),'''# 第二部分交付：视盘中心与黄斑中心检测（1＋2＋3）

这是可直接转交给组员的完整交付包。所有入口明确使用1＋2＋3：血管弓方向修正、相对位置校正、原图局部精定位。提供413张原图与原值标注、全部两中心坐标、413张定位叠加图、误差统计、失败分析、对应PPT页面和可运行代码。

## 接收后先做什么

1. 完整解压，再双击 `打开结果.bat`（或 `index.html`）。直接查看已生成的结果不需要Python或联网。
2. 给负责空域对齐的同学使用 `results/centers_for_alignment_123.csv`，共413张，坐标均为输入原图的零基 `(x,y)`。
3. 汇报页在 `presentation/第二部分_中心检测_123.pptx`，是本模块页面，可复制进小组总PPT。`presentation/讲解提纲.md`说明取舍与口头讲法。
4. 如需重新运行，安装Python 3.10或更新版本，双击 `安装依赖.bat`，再运行 `运行示例.bat` 或 `重新评估330张.bat`。安装依赖需要网络，已生成结果可离线查看。

## 交付清单与分工要求

| 分工要求 | 对应文件 |
|---|---|
| 视盘/黄斑检测代码 | `retina_centers/`、`run_detection.py`、两个随包模型 |
| 逐图中心坐标 | `results/centers_all_413_123.csv`、同名JSONL |
| 给对齐模块的坐标 | `results/centers_for_alignment_123.csv` |
| 定位叠加图 | `results/development_123/overlays/`、`results/validation_123/overlays/` |
| 误差统计 | `results/summary_123.json`、逐图CSV中的误差列 |
| 失败案例与改进对比 | `docs/失败案例.html`、`results/comparison_123/index.html` |
| 对应PPT页面 | `presentation/第二部分_中心检测_123.pptx`、讲解提纲 |
| 方法和集成说明 | `docs/算法与接口说明.md`、`integration_example.py` |

## 当前结果及数据范围

教师的IDRiD training包内413张图，种子2026固定划分83张development和330张validation。位置模型仅在83张拟合。330张此前已查看，本包统计是同图回归对比，不是未见独立测试或IDRiD官方测试。互联网更大标注集尚未测试。

330张的视盘平均误差58.86px、中位54.12px、≤5% FOV为99.1%；黄斑平均62.66px、中位46.81px、P90为117.02px、最大526.02px、≤5% FOV为93.0%。FOV阈值为项目自定指标，课程没有给出该误差达标线。

三项组合相对2＋3的均值略好，但P90与≤5%略差。按本次交付请求，交付入口固定三项组合；底层原 `CenterDetector()` 仍是此前2＋3模式，集成请使用 `TripleCenterDetector()` 或本包 `integration_example.detect_centers()`。

## 运行与集成

```powershell
python -m pip install -r requirements.txt
python run_detection.py detect --input data/idrid/images/IDRiD_010.jpg --output results/rerun_example --debug
python run_detection.py evaluate --split validation --output results/rerun_validation_123
python -m unittest discover -s tests -v
python verify_delivery.py --run-example
```

`run_detection.py`自动指定triple，也可显式传 `--fovea-method`做方法比较。重跑输出在独立目录，不覆盖冻结结果。模型随代码提供，正常检测不需要重新训练。集成复制 `retina_centers/` 时必须包含 `models/`。

绿色＋为人工点，黄色×为视盘预测，青色×为黄斑预测。原图尺寸4288×2848，本批估计FOV直径约2842px，≤5%约为误差≤142px。预测点为浮点，绘图才取整，不能再次缩放。人工值按源CSV原值保留，未猜测零/一基偏移。

全包文件列在 `文件清单_SHA256.json`。`verify_delivery.py`可检查文件完整性；加 `--run-example`可从原图核对单张推理。仅查看结果不需要安装依赖。原始论文和其他组员数据不放入本包，保留在原工作目录。
''')
    text(Path('run_detection.py'),'''"""Portable handoff entry: use priority 1+2+3 unless explicitly overridden."""
import sys
from retina_centers.__main__ import main
if __name__ == '__main__':
    if not any(a == '--fovea-method' or a.startswith('--fovea-method=') for a in sys.argv[1:]):
        sys.argv.extend(['--fovea-method','triple'])
    raise SystemExit(main())
''')
    text(Path('integration_example.py'),'''"""Group integration entry; uint8 OpenCV BGR input, original-image (x,y)."""
from retina_centers import TripleCenterDetector
_detector = None
def detect_centers(image):
    global _detector
    if _detector is None:
        _detector = TripleCenterDetector()
    return _detector.detect(image)
if __name__ == '__main__':
    import json,sys
    from pathlib import Path
    from retina_centers.detector import read_image
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data/idrid/images/IDRiD_010.jpg'
    print(json.dumps(detect_centers(read_image(path)).to_dict(),ensure_ascii=False,indent=2))
''')
    bat_head='@echo off\r\nchcp 65001 >nul\r\nsetlocal\r\npushd "%~dp0"\r\n'
    text(Path('打开结果.bat'),bat_head+'start "" "index.html"\r\npopd\r\n')
    text(Path('安装依赖.bat'),bat_head+'python -m pip install -r requirements.txt\r\npopd\r\npause\r\n')
    tail='\r\nif errorlevel 1 (\r\n echo 运行失败，请检查Python和依赖，详细信息见上方。\r\n popd\r\n pause\r\n exit /b 1\r\n)\r\n'
    text(Path('运行示例.bat'),bat_head+'python run_detection.py detect --input data/idrid/images/IDRiD_010.jpg --output results/rerun_example --debug'+tail+'start "" "results/rerun_example/overlays"\r\npopd\r\npause\r\n')
    text(Path('重新评估330张.bat'),bat_head+'python run_detection.py evaluate --split validation --output results/rerun_validation_123'+tail+'start "" "results/rerun_validation_123/index.html"\r\npopd\r\npause\r\n')
    text(Path('docs/算法与接口说明.md'),'''# 方法与组员接口

## 输入与输出

输入uint8、H×W×3的OpenCV BGR眼底图。预测只接收图像，不读取人工点或图像编号。调用 `TripleCenterDetector().detect(image)`，返回 `od_center`、`fovea_center`、`od_radius`、`fov_diameter`、启发式分数和复核提示。前两项为原图零基浮点 `(x,y)`，x向右、y向下。RGB输入需先转BGR。正常推理不改原图。

给空域对齐模块使用 `results/centers_for_alignment_123.csv`：image_id、split、image_path、width、height、od_x、od_y、fovea_x、fovea_y。image_path相对于交付包根目录。可用两中心的方向和间距求相似变换，是否水平翻转由对齐模块根据参考图决定。本模块不执行后续空域变换。

## 视盘定位

缩小整图，分割可见视野，生成多个局部亮区候选。综合圆形度、椭圆轴比、尺度、紧致程度、环周亮度变化与局部血管方向评分。多尺度Hessian提取暗线，检查两侧均比中间亮，抑制亮斑单侧边缘。比较候选邻域的粗血管径向一致性、方向多样性、角度覆盖与支撑量，区分单根经过与多方向汇聚。血管证据不足时回退外观评分。局部一致时融合亮区质心。

## 黄斑1＋2＋3

1. 血管弓方向：拟合上下主血管弓，以视盘附近血管起点约束中轴。仅可靠时旋转粗黄斑位置先验与搜索区域。实际角度为拟合角度×启发式质量×0.35，证据不足沿用原粗定位。
2. 相对位置校正：以预测视盘为原点，用估计FOV半径R归一化粗黄斑位移并统一左右方向。小型岭回归以 `[1,u-0.9,v-0.1]` 预测位置残差，移动最多0.15R。模型仅由83张开发图拟合，随包提供。
3. 原图精定位：在候选附近裁剪半宽约0.25R的原图，最大边长768。绿色通道闭运算减轻细血管影响，用0.025R、0.045R、0.065R三个尺度找局部暗区。搜索半径0.075R，排除弱对比、边界极值、暗斑曲率不足与尺度不一致情况。至少两个尺度支持才细化，否则保留输入点。

直接串联与配套重拟合曾在83张开发图上五折比较，选择前者后冻结到330张回归图。不存在按图像编号保存人工坐标的推理例外。辅助血管响应仅服务于定位，不替代第三位同学的正式血管分割与填充。

## 指标与标记

像素误差 `e=sqrt((x预测-x人工)^2+(y预测-y人工)^2)`，FOV误差 `e/估计视野直径`。FOV用视野包围盒短边估计，本批约2842px。≤5%是点间误差不超过直径5%，约142px。该阈值由项目自定，课程未指定数值误差上限。失败样本仍在成功率分母，原人工值不猜测零/一基偏移。

标记图的人工点为绿色＋，视盘预测为黄色×，黄斑预测为青色×。调试局部图品红＋是阶段输入，青色×是阶段输出，均非人工点。响应分数来自粗定位，是启发式值，不是正确概率。

## 评价范围与局限

413张均来自教师提供的IDRiD training包，83张开发、330张回归。回归图此前已查看，当前分数不能当作未见独立测试。开发折外成绩用于选型，也不是无偏外部估计。外部更大标注集未测试。

强反光、低对比、暗区外观变化和错误粗定位仍可造成大误差；视盘错误会传递到黄斑。局部搜索无法从远离正确位置的粗候选恢复。大角度旋转、偏心裁剪与超广角需要另行适配。自动复核提示不保证发现所有错误，od_radius也不是可靠的视盘分割边界。

课程参考：课程说明PPT第4、5、6页，陈本智博士论文第2.4节及Neurocomputing 2018论文。当前实现是本项目的传统图像处理加小型统计回归，未宣称精确复现论文所引用的独立检测器。
''')
    val=[r for r in rows if r['split']=='validation'];by_id={r['image_id']:r for r in val}
    cases=list(dict.fromkeys(['IDRiD_006','IDRiD_275','IDRiD_148']+[r['image_id'] for r in sorted(val,key=lambda r:-float(r['od_error_px']))[:3]]))
    cards=[]
    explanations={'IDRiD_006':'相对2＋3黄斑误差93.96→41.37px，展示方向改变后的改善。',
                  'IDRiD_275':'相对2＋3黄斑误差54.39→150.47px，展示三项叠加后的退化。局部响应并不保证与人工点一致。',
                  'IDRiD_148':'黄斑误差526.02px，粗定位偏离且局部搜索范围有限，仍未恢复到人工点。'}
    for name in cases:
        r=by_id[name];cards.append(f'<article><h2>{name}</h2><p>视盘{float(r["od_error_px"]):.2f}px，黄斑{float(r["fovea_error_px"]):.2f}px。{explanations.get(name,"视盘误差自动排序靠前的样本，需结合候选和原图进一步判断，未作确定原因诊断。")}</p><a href="../results/{r["overlay_path"]}"><img loading="lazy" src="../results/{r["overlay_path"]}"></a></article>')
    text(Path('docs/失败案例.html'),'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>定位案例与失败分析</title><style>body{max-width:1080px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}img{max-width:100%}article{margin:38px 0}a{color:#126c91}</style><h1>定位案例与失败分析</h1><p>绿色＋人工点，黄色×视盘预测，青色×黄斑预测。案例经过选择，不代表随机样本。像素均为原图尺度。</p><p><a href="../index.html">返回交付首页</a> · <a href="../results/comparison_123/index.html">2＋3与三项组合左右对照</a></p>'+''.join(cards)+'</html>')
    text(Path('index.html'),'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>第二部分交付：两中心检测1＋2＋3</title><style>body{max-width:1080px;margin:40px auto;padding:0 24px;font:17px/1.8 "Microsoft YaHei",sans-serif;color:#243044}h1{font-size:32px}a{color:#126c91}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #ddd}code{background:#eef3f6;padding:3px 6px}</style>
<h1>视盘中心与黄斑中心检测</h1><p>第二部分完整交付 · 1＋2＋3组合 · 原图坐标输出</p>
<p><a href="README.md">先读使用说明</a> · <a href="presentation/第二部分_中心检测_123.pptx">对应PPT页面</a> · <a href="presentation/讲解提纲.md">讲解提纲</a> · <a href="docs/算法与接口说明.md">方法与组员接口</a></p>
<h2>全部坐标与标记图</h2><p><a href="results/centers_for_alignment_123.csv">给对齐模块的413张坐标</a> · <a href="results/centers_all_413_123.csv">全部坐标、人工点和误差CSV</a> · <a href="results/centers_all_413_123.jsonl">结构化JSONL</a></p>
<p><a href="results/validation_123/index.html">330张回归图：标记图与统计</a> · <a href="results/development_123/index.html">83张开发图：已拟合输出</a> · <a href="docs/失败案例.html">改善、退化与失败案例</a></p>
<table><tr><th>330张回归图</th><th>均值 px</th><th>中位 px</th><th>P90 px</th><th>≤5% FOV</th></tr><tr><td>视盘</td><td>58.86</td><td>54.12</td><td>104.29</td><td>99.1%</td></tr><tr><td>黄斑1＋2＋3</td><td>62.66</td><td>46.81</td><td>117.02</td><td>93.0%</td></tr></table>
<p>413张原图已随包提供。位置模型仅用83张开发图拟合。330张此前已经查看，因此属于同图回归对比，不能视为未见独立测试。外部更大标注集尚未测试。FOV阈值是项目自定指标。</p>
<h2>方法比较与复现</h2><p><a href="results/combination_123/index.html">三项组合开发选型与回归对比</a> · <a href="results/comparison_123/index.html">2＋3与1＋2＋3逐图左右对照</a> · <a href="results/combination_123/verification.json">已有核对记录</a></p>
<p>查看结果可离线完成。重新运行先安装Python及requirements.txt中的依赖，再双击“运行示例.bat”或“重新评估330张.bat”。本交付入口明确使用三项组合。重跑输出位于独立目录。</p>
<p>绿色＋人工点，黄色×视盘预测，青色×黄斑预测。坐标为原图零基浮点(x,y)，无需再次缩放。</p></html>''')


def finalize():
    assert (PACKAGE/'presentation/第二部分_中心检测_123.pptx').is_file()
    parser=Links()
    for p in PACKAGE.rglob('*.html'):
        parser=Links();parser.feed(p.read_text(encoding='utf8'))
        for link in parser.links:
            if not urlsplit(link).scheme and not link.startswith('#'):
                target=(p.parent/unquote(link.split('#')[0])).resolve()
                assert target.is_relative_to(PACKAGE.resolve()) and target.is_file(),(p,link)
    entries=[]
    for p in sorted(PACKAGE.rglob('*')):
        if p.is_file() and p.name!='文件清单_SHA256.json' and '__pycache__' not in p.parts:
            entries.append(dict(path=p.relative_to(PACKAGE).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    text(Path('文件清单_SHA256.json'),json.dumps(dict(package='第二部分_视盘与黄斑中心检测_123交付版',inference_method='triple',image_count=413,development_count=83,regression_count=330,files=entries),ensure_ascii=False,indent=2))
    if ARCHIVE.exists():raise FileExistsError(f'Will not overwrite {ARCHIVE}')
    with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(PACKAGE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path(PACKAGE.name)/p.relative_to(PACKAGE))
    with zipfile.ZipFile(ARCHIVE) as z:assert z.testzip() is None
    print('Final archive:',ARCHIVE,'MiB:',round(ARCHIVE.stat().st_size/1024**2,1),'files:',len(entries)+1,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['prepare','finalize'])
    args=parser.parse_args();prepare() if args.phase=='prepare' else finalize()
