<h1 align="center">BiALP-UNet</h1>

<p align="center">
  <strong>Bidirectional Feedback between Adaptive Local PCA and U-Net for Retinal Lesion Detection</strong><br>
  基于自适应局部 PCA 与 U-Net 双向反馈的眼底病灶检测方法
</p>

<p align="center">
  <a href="https://github.com/Lyrics6/BiALP-UNet/releases/tag/official">正式版下载</a>　·　
  <a href="#快速运行">快速运行</a>　·　
  <a href="docs/项目介绍.md">方法与实验</a>　·　
  <a href="docs/外部数据库结果.md">跨库评测</a>　·　
  <a href="https://github.com/Lyrics6/BiALP-UNet/releases/download/official/BiALP-UNet-classroom.zip">课堂展示包</a>
</p>

如果眼底照片里已经有病灶，怎样估计这个位置原本的样子？BiALP-UNet 先从周围组织推测正常背景，让 U-Net 找出可疑区域，再降低这些区域对下一轮重建的影响。

![自适应局部 PCA 向 U-Net 提供正常背景和残差，U-Net 将疑似病灶的位置反馈给 PCA](docs/feedback.png)

**自适应局部 PCA**　将局部区域划成 5 × 5 的网格，用周围 24 格预测中心格。每格边长分别取 3、7、15 像素。模型根据周围组织的可见程度、定位风险和多尺度预测的一致性，逐点调整全局背景与局部重建的权重。

**双向反馈**　首轮 U-Net 同时查看眼底图、背景估计和两者的差异。PCA 根据网络标出的疑点重新拟合背景，U-Net 再检测一次。两轮结果有分歧时，模型结合血管位置、填充区域和背景变化判断哪一轮更可信。

## 从一张照片看检测过程

![IDRiD 186 的归一化输入、首轮背景、异常响应和最终病灶候选，四图位于同一坐标系](docs/case-186.png)

在 **IDRiD_186** 中，左下方的亮斑在首轮背景里仍有残留。第三幅图越亮，表示与估计背景相差越大。最后一幅的青色区域是经过第二轮检测、多尺度补检和视盘保护后保留的候选。四图已对齐，实际输出保留原图坐标。

这是 15 张配对图中 Dice 最高的一张（0.5396）。[查看人工标注对照](teacher65/展示结果/展示图/IDRiD_186_拓展.png) · [查看误报较多的 058](teacher65/展示结果/展示图/IDRiD_058_拓展.png)

<details>
<summary><b>双向反馈和自适应局部 PCA 各自带来了什么？</b></summary>

在同一组 120 张 DDR 图像上，自适应重建把可估计背景的范围从有效视野的 95.18% 扩大到接近 100%。保持新版异常评分不变，病灶 Dice 从 0.1894 提升至 0.1954。覆盖范围衡量哪些位置能得到估计，重建质量需要另行评价。

首轮误报也会被反馈放大。以下两组 DDR 的分阶段对照显示，加入逐像素可信度判断后，两组的 Dice 都超过了首轮检测。

| 反馈实验 | DDR 40 张 Dice | DDR 另 44 张 Dice |
|---|---:|---:|
| 首轮整图检测 | 0.3668 | 0.2794 |
| 加入疑点反馈和二次重建 | 0.3607 | 0.2795 |
| 再加入逐像素可信度判断和修复区保护 | **0.3828** | **0.3175** |

[背景重建对照](adaptive_pca_3/matched/results.json) · [反馈实验](unet_stage4/feedback/results/summary.json) · [可信度实验](unet_stage4/trust/results/summary.json)

</details>

## 正式版结果

| 评测组 | 命中块 / 标注块 | 像素召回率 | 像素精确率 | Dice |
|---|---:|---:|---:|---:|
| [IDRiD · 15 张课堂配对图](teacher65/展示结果/03_老师病灶15张.csv) | 2,646 / 3,498 | 61.44% | 33.14% | 0.4183 |
| [TJDR · 60 张训练图五折留出](stage6/experiments651/folds.csv) | 1,887 / 2,165 | 61.25% | 46.52% | 0.4770 |
| [DDR · 104 张跨库回查](stage6/experiments651/summary.csv) | 3,021 / 4,538 | 59.04% | 27.51% | 0.3251 |

每类人工标注按八连通分块，预测并集与标注块重叠至少一个原图像素即计为命中。后三列先逐图计算再取均值。RFMiD 的 48 张正常图平均误报面积占有效视野的 0.3288%。

**评测范围**　TJDR 按大病灶筛选，课堂图与定位开发数据有重叠，各组都参与过方案复核。DDR 的精确率仍偏低，结果仅用于课程研究，不能据此判断临床有效性。

<details>
<summary><b>展开查看视盘保护、基础任务与数据用量</b></summary>

![视盘保护前后对照](teacher65/展示结果/展示图/视盘误报抑制.jpg)

视盘分割网络使用 54 对 IDRiD 图像与轮廓训练。加入视盘保护后，15 张配对图的盘内误报像素减少 **74.43%**，全图误报像素减少 **4.31%**。三组数据原有的 7,554 块命中全部保留，仍有 4 块合计少覆盖 190 个像素。[查看受影响的标注块](stage6/experiments651/affected_blocks.csv)

- [双中心定位](teacher65/展示结果/01_老师双中心413条.csv) 共 413 条记录，去重后 408 张。视盘与黄斑的平均误差分别为 16.16 和 28.37 px。
- [血管分割](teacher65/展示结果/02_老师血管33张.csv) 在 DRIVE、STARE、HRF 的 20、4、9 张留出图上，平均 Dice 分别为 0.7702、0.7619、0.7227。
- [数据用量](teacher65/展示结果/00_数据库汇总.csv) 涵盖 8 个数据库约 3,476 张照片，包括训练、校准、历史对照和评测。重复使用的照片只计一次。

</details>

## 快速运行

已验证环境为 Windows、Python 3.12 和支持 CUDA 与 BF16 的 NVIDIA GPU。只看结果可直接下载[课堂精选包](https://github.com/Lyrics6/BiALP-UNet/releases/download/official/BiALP-UNet-classroom.zip)，无需安装模型。

1. 下载并解压[正式版源码](https://github.com/Lyrics6/BiALP-UNet/archive/refs/tags/official.zip)，或克隆本仓库。
2. 将[模型权重包](https://github.com/Lyrics6/BiALP-UNet/releases/download/official/BiALP-UNet-weights.zip)放到项目根目录，保留 ZIP 格式。视盘模型已随源码提供。
3. 在根目录打开 PowerShell，将最后一行的示例路径替换为自己的照片或文件夹。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py install_weights.py BiALP-UNet-weights.zip
& $py -B -X utf8 run.py --image "D:\images\sample.jpg" --output out
```

**输出**　单图结果保存在 `out/lesions.png`，白色表示病灶候选。批量输入时，每张图写入同名子目录。请使用空的输出目录并保持 Python 断言开启。

## 项目资料

- **实现代码**　[配准与预处理](basic_fusion/) · [全局 PCA](robust_pca_12/) · [自适应局部 PCA](adaptive_pca_3/) · [U-Net 反馈](unet_stage4/feedback/) · [多尺度补检](stage6/experiments65/) · [视盘保护](stage6/experiments651/)
- **实验复核**　[227 张掩膜](stage6/experiments651/BCD/) · [逐图数据](stage6/experiments651/photos.csv) · [视盘保护消融](stage6/experiments651/方案对比.csv) · [补检消融](stage6/experiments65/ablation/summary.csv)
- **课程展示**　[讲解顺序与图例](teacher65/展示结果/展示说明.md) · [交互展示目录](teacher65/展示结果/)。下载后在本地打开该目录的 `index.html`，可查看 16 张课堂图的处理过程和 33 张血管复核图。081 仅用于展示困难定位。

仓库提供推理代码和评测材料。重新训练及复算历史实验需要另行准备原始数据和中间缓存。请遵守各数据库和课程材料的使用与分发条件。
