# RetinaCoPCA

**基于自适应 PCA 与 U-Net 双向协作的眼底病灶检测**

数字图像处理课程项目，最终版本为 **6.5 均衡融合版（joint）**。从彩色眼底照片开始，先定位视盘和黄斑，再估计正常背景。U-Net 利用原图与重建差异预测疑点，再反馈给 PCA 调整重建权重。最后分开补检微小病灶和低对比度大片区域，输出原图坐标的病灶候选掩膜。

[项目介绍](docs/项目介绍.md) · [课堂展示说明](teacher65/展示结果/展示说明.md) · [外部结果与案例](docs/外部数据库结果.md) · [最终版方案对照](stage6/experiments65/release/方案对比.csv) · [权重下载](https://github.com/Lyrics6/RetinaCoPCA/releases/tag/v6.5)

![从原图到异常检测](teacher65/展示结果/展示图/IDRiD_186_拓展.jpg)

上图是 15 张配对图中 Dice 最高的案例。左下为第一轮 PCA 异常响应。右下的绿色、橙色和粉色分别表示命中、漏检和误报。全组均值见下表。

## 课堂成果

| 评价对象 | 样本与结果 |
|---|---|
| [老师提供的定位图](teacher65/展示结果/01_老师双中心413条.csv) | 413 条记录，去重 408 张。视盘、黄斑平均误差分别为 16.16 和 28.37 px |
| [血管子模块](teacher65/展示结果/02_老师血管33张.csv) | DRIVE 20 张、STARE 4 张、HRF 9 张，平均 Dice 分别为 0.7702、0.7619、0.7227 |
| [老师原图与外部同照片标注配对](teacher65/展示结果/03_老师病灶15张.csv) | 15 张，命中 2646/3498 块。平均 Dice 0.4116，像素召回率 61.44%，精确率 32.36% |
| [TJDR 大病灶专项](stage6/experiments65/release/folds.csv) | 60 张训练集精选图五折留出，命中 1887/2165 块。平均 Dice 0.4701，像素召回率 61.25%，精确率 45.40% |
| [DDR 与 RFMiD 回查](stage6/experiments65/release/metrics.json) | DDR 84 张与 20 张组 Dice 为 0.3255 和 0.3090。两组正常图平均误报面积占视野 0.3351% 和 0.3253% |

[打开展示目录](teacher65/展示结果/)后可下载仓库，在本地浏览器中打开该目录的 `index.html`。其中有 16 张老师原图的处理结果、33 张血管测试图的复核材料、四类病灶局部图及失败案例。图号 081 仅作困难定位示例。单独的原始 JPG 与完整训练数据库未收录。

病灶命中只需预测与该类标注块重叠至少 1 个原图像素。类型提示用于复核，表格评估四类病灶的并集。TJDR 使用经过筛选的训练图，方案选择参考过留出结果。老师图像与定位开发数据有重叠。DDR 上召回提高伴随误报增加。结果只适用于课程实验，尚未证明患者级独立或临床有效性。

## 运行 6.5

在 Windows、Python 3.12 和支持 CUDA 与 bfloat16 的 NVIDIA GPU 环境运行。请保留目录结构和原始文件字节，模型加载时会校验关键文件的 SHA-256。

1. 克隆本仓库，将 Release 中的 `RetinaCoPCA-6.5-weights.zip` 下载到仓库根目录。
2. 在根目录的 PowerShell 中执行下列命令。安装脚本逐项核对权重，只写入清单中缺少的文件。
3. 将最后一行中的输入路径换成自己的彩色眼底照片，输出使用新目录。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py install_weights.py RetinaCoPCA-6.5-weights.zip
& $py -B -X utf8 stage6/experiments65/run_image.py --image "D:\images\sample.jpg" --output out
```

正式结果为 **`out/stage65_joint.png`**。白色区域为候选。另有分型辅助提示和对照掩膜，`stage65_balanced.png` 是限面积对照。运行时保留 Python 断言。批量输入可用同一目录下文件主名互异的图像。新照片用五折模型集成，已知 TJDR 文件按摘要匹配对应的留出折。

## 目录导航

- [基础任务](basic_fusion/) 与 [基础模型](basic_v6/) 完成双中心、对齐、颜色归一化、血管分割和填充。
- [稳健全局 PCA](robust_pca_12/)、[自适应背景](adaptive_pca_3/) 与 [U-Net 协作](unet_stage4/) 负责背景重建与初步检测。
- [第五阶段](stage5/) 与 [第六阶段](stage6/) 包含候选筛选、区域生长、专项训练、融合与评价代码。[第五阶段历史报告](report/) 保留 5.6 的外部结果。
- [TJDR 正式掩膜](stage6/experiments65/release/joint/)、[逐图](stage6/experiments65/release/photos.csv)、[逐块](stage6/experiments65/release/objects.csv) 和 [消融数据](stage6/experiments65/ablation/summary.csv) 用于复核。
- [数据用量](teacher65/展示结果/00_数据库汇总.csv) 涵盖八个数据库、约 3476 张照片，包括历史对照、校准和评测。各阶段重复使用的数据不累加。第六阶段 6.5 每折普通组 347 张、扩充组 400 张。

仓库以最终推理、代码审阅和结果展示为目标。训练、历史实验复算及重新生成图集还需要原数据、缓存和历史中间文件。部分阶段文档保留了当时的本地目录说明。请按各数据集授权条件使用图片、代码和衍生材料，未经授权请勿对外分发。
