"""Build a local, data-backed report separating screening and localization."""
from pathlib import Path
from collections import Counter
import csv
import html
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from methods import ROOT, MODELS, read

LABELS = dict(normal_pca="正常背景 PCA（上限32）", paper3="论文3：共享噪声低秩", paper4="论文4：个体化背景",
              source_pca="源图保真 PCA 重训（上限20）", he="固定 V6 出血分支", source_he="源图保真 PCA＋出血",
              normal_pca96="正常背景 PCA（上限96）", source_pca96="源图保真 PCA 重训（上限96）",
              source_he96="源图保真 PCA96＋出血", fusion_mean_z="五分支均值融合", fusion_max_z="五分支最大值融合",
              fusion96_mean_z="提高PCA上限后的均值融合", fusion96_max_z="提高PCA上限后的最大值融合",
              spatial_pca="PCA96＋正常位置残差归一化", spatial_he="位置归一化PCA＋出血")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{100 * value:.1f}%"


def bootstrap(folder, a, b=None, repeats=1000):
    ra = rows(folder / (a + ".csv"))
    lookup = {r["image_id"]: r for r in ra}
    rb = {r["image_id"]: r for r in rows(folder / (b + ".csv"))} if b else None
    sources = sorted({r["source_dataset"] for r in ra})
    grouped = {(s, y): [r["image_id"] for r in ra if r["source_dataset"] == s and int(r["label"]) == y]
               for s in sources for y in (0, 1)}
    rng = np.random.default_rng(20261212)
    distribution = []
    for _ in range(repeats):
        values = []
        for source in sources:
            ids = [k for y in (0, 1) for k in rng.choice(grouped[source, y], len(grouped[source, y]), replace=True)]
            y = [int(lookup[k]["label"]) for k in ids]
            score = roc_auc_score(y, [float(lookup[k]["image_score"]) for k in ids])
            if rb:
                score -= roc_auc_score(y, [float(rb[k]["image_score"]) for k in ids])
            values.append(score)
        distribution.append(np.mean(values))
    low, high = np.quantile(distribution, [.025, .975])
    return dict(method=a, reference=b, lower=float(low), upper=float(high), repeats=repeats,
                unit="Within-source, label-stratified image bootstrap; patient independence is not established")


def error_gallery():
    import evaluate_lesions as lesions
    dev = read(ROOT / "evaluation_round1/summary.json")
    method = next(n for n in dev["ranking"] if not n.startswith("fusion"))
    records = read(ROOT / "lesion_benchmark_round1" / (method + ".json"))
    examples = sorted(records, key=lambda r: r["native_dice"])[:3]
    source = {r["image_id"]: r for r in read(ROOT / "heldout_manifest_v2.json")["rows"]}
    lesions.init(method)
    directory = ROOT / "report_cases"
    directory.mkdir(exist_ok=True)
    cards = []
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    except OSError:
        font = ImageFont.load_default()
    for row in examples:
        record = source[row["image_id"]]
        prediction = lesions.prediction(record)
        arrays = prediction["arrays"]
        truth = lesions.ground_truth(record, arrays["matrix"], arrays["fov"])
        union = np.logical_or.reduce(list(truth.values()))
        rgb = arrays["normalized"]
        gt, pred = rgb.copy(), rgb.copy()
        gt[union] = (.4 * gt[union] + .6 * np.array([30, 240, 90])).astype(np.uint8)
        mask = prediction["native"]
        pred[mask] = (.4 * pred[mask] + .6 * np.array([255, 40, 40])).astype(np.uint8)
        yy, xx = np.where(arrays["fov"])
        box = (slice(max(0, yy.min() - 4), min(rgb.shape[0], yy.max() + 5)),
               slice(max(0, xx.min() - 4), min(rgb.shape[1], xx.max() + 5)))
        views = [Image.fromarray(a[box]) for a in (rgb, gt, pred)]
        width = 360
        height = round(views[0].height * width / views[0].width)
        panel = Image.new("RGB", (width * 3, height + 38), "white")
        draw = ImageDraw.Draw(panel)
        for i, (image, title) in enumerate(zip(views, ("V6归一化输入", "绿色：可用病灶标注", "红色：候选区域"))):
            panel.paste(image.resize((width, height)), (width * i, 38))
            draw.text((width * i + 8, 7), title, fill="black", font=font)
        filename = row["image_id"] + ".png"
        panel.save(directory / filename)
        cards.append(f'<figure><figcaption>{html.escape(row["image_id"])} · Dice={row["native_dice"]:.4f} · Recall={row["native_recall"]:.4f}</figcaption><img src="report_cases/{filename}" alt="输入、可用真值与预测候选对照"></figure>')
    return "".join(cards)


def branch_contributions(winner):
    if not winner.startswith("fusion"):
        return []
    config = read(ROOT / "evaluation_round1" / (winner + "_calibration.json"))
    members = config["members"]
    records = {n: {r["image_id"]: r for r in rows(ROOT / "evaluation_round1" / (n + ".csv"))} for n in members}
    ids = sorted(records[members[0]])
    columns = []
    for name in members:
        reference = np.asarray(config["reference_calibration_scores"][name])
        columns.append((np.array([float(records[name][k]["image_score"]) for k in ids]) - reference.mean()) / max(float(reference.std()), 1e-6))
    matrix = np.stack(columns, axis=1)
    reduce = np.mean if "_mean_" in winner else np.max

    def auc(score):
        result = []
        for source in ("IDRiD", "RFMiD"):
            ix = [i for i, k in enumerate(ids) if records[members[0]][k]["source_dataset"] == source]
            y = [int(records[members[0]][ids[i]]["label"]) for i in ix]
            result.append(roc_auc_score(y, score[ix]))
        return float(np.mean(result))

    full = auc(reduce(matrix, axis=1))
    result = []
    for index, name in enumerate(members):
        removed = auc(reduce(np.delete(matrix, index, axis=1), axis=1))
        result.append(dict(removed=name, full_macro_auc=full, without_macro_auc=removed, contribution=full - removed,
                           scope="Development-only score deletion diagnostic; no refit or change to the locked model"))
    return result


def main():
    dev = read(ROOT / "evaluation_round1/summary.json")
    test = read(ROOT / "evaluation_holdout/summary.json")
    lesion = read(ROOT / "lesion_benchmark_round1/summary.json")
    protocol = read(ROOT / "protocol_v2.json")
    lock = read(ROOT / "selection_lock.json")
    winner = lock["provisional_winner"]
    best_spatial = next(n for n in dev["ranking"] if not n.startswith("fusion"))
    uncertainty = dict(
        winner_development=bootstrap(ROOT / "evaluation_round1", winner),
        winner_RFMiD_holdout=bootstrap(ROOT / "evaluation_holdout", winner),
        rank_ablation_normal=bootstrap(ROOT / "evaluation_round1", "normal_pca96", "normal_pca"),
        rank_ablation_source=bootstrap(ROOT / "evaluation_round1", "source_pca96", "source_pca"),
        spatial_ablation=bootstrap(ROOT / "evaluation_round1", "spatial_pca", "normal_pca96"),
        fusion_vs_best_spatial=bootstrap(ROOT / "evaluation_round1", winner, best_spatial))
    (ROOT / "uncertainty.json").write_text(json.dumps(uncertainty, ensure_ascii=False, indent=2), encoding="utf8")

    image_rows = []
    flat = []
    for name in dev["ranking"]:
        d = dev["methods"][name]
        t = test["methods"][name]["by_source"]["RFMiD"]
        image_rows.append(f'<tr><td>{html.escape(LABELS[name])}{" ★" if name == winner else ""}</td><td>{d["by_source"]["IDRiD"]["auc"]:.4f}</td><td>{d["by_source"]["RFMiD"]["auc"]:.4f}</td><td>{d["macro_source_auc"]:.4f}</td><td>{t["auc"]:.4f}</td><td>{percent(t["sensitivity"])}</td><td>{percent(t["specificity"])}</td></tr>')
        flat.append(dict(method=name, dev_IDRiD_auc=d["by_source"]["IDRiD"]["auc"],
                         dev_RFMiD_auc=d["by_source"]["RFMiD"]["auc"], dev_macro_auc=d["macro_source_auc"],
                         holdout_RFMiD_auc=t["auc"], holdout_sensitivity=t["sensitivity"], holdout_specificity=t["specificity"]))
    with (ROOT / "image_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    pixel_rows = []
    for name, record in lesion["methods"].items():
        n, c = record["native"], record["common"]
        pixel_rows.append(f'<tr><td>{html.escape(LABELS[name])}</td><td>{n["macro_dice"]:.4f}</td><td>{percent(n["macro_recall"])}</td><td>{percent(n["macro_precision"])}</td><td>{c["macro_dice"]:.4f}</td><td>{percent(record["mean_analysis_coverage"])}</td></tr>')
    rank_rows = []
    for low, high in (("normal_pca", "normal_pca96"), ("source_pca", "source_pca96"), ("source_he", "source_he96"), ("normal_pca96", "spatial_pca")):
        a, b = dev["methods"][low]["macro_source_auc"], dev["methods"][high]["macro_source_auc"]
        rank_rows.append(f'<tr><td>{LABELS[low]} → {LABELS[high]}</td><td>{a:.4f}</td><td>{b:.4f}</td><td>{b-a:+.4f}</td></tr>')
    p4 = rows(ROOT / "evaluation_round1/paper4.csv")
    label = np.array([int(r["label"]) for r in p4])
    any_pixel = np.array([int(r["threshold_pixels"]) > 0 for r in p4])
    old_sens = float(any_pixel[label == 1].mean())
    old_spec = float((~any_pixel[label == 0]).mean())
    new_p4 = dev["methods"]["paper4"]["by_source"]["pooled"]
    contributions = dict(rank_delta={high: dev["methods"][high]["macro_source_auc"] - dev["methods"][low]["macro_source_auc"]
                                    for low, high in (("normal_pca", "normal_pca96"), ("source_pca", "source_pca96"), ("source_he", "source_he96"), ("normal_pca96", "spatial_pca"))},
                         paper4_same_model_image_rule=dict(any_pixel_sensitivity=old_sens, any_pixel_specificity=old_spec,
                            calibrated_image_sensitivity=new_p4["sensitivity"], calibrated_image_specificity=new_p4["specificity"]))
    contributions["fusion_branch_diagnostic"] = branch_contributions(winner)
    branch_rows = "".join(f'<tr><td>去掉{LABELS[r["removed"]]}</td><td>{r["without_macro_auc"]:.4f}</td><td>{r["contribution"]:+.4f}</td></tr>'
                          for r in contributions["fusion_branch_diagnostic"])
    (ROOT / "contributions.json").write_text(json.dumps(contributions, ensure_ascii=False, indent=2), encoding="utf8")
    winner_dev = dev["methods"][winner]["macro_source_auc"]
    winner_test = test["methods"][winner]["by_source"]["RFMiD"]
    ci = uncertainty["winner_RFMiD_holdout"]
    gallery = error_gallery()
    gallery_method = next(n for n in dev["ranking"] if not n.startswith("fusion"))
    output = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V6统一输入的病灶拓展比较</title>
<style>body{{margin:0;background:#f3f6fa;color:#1c2a3b;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1180px;margin:auto;padding:30px 22px 60px}}h1{{font-size:29px}}h2{{font-size:22px;margin-top:32px}}section{{background:white;border:1px solid #dbe3ed;padding:22px;border-radius:12px;margin:18px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #dbe3ed;text-align:left;padding:9px}}th{{background:#eef3f8}}.table{{overflow-x:auto}}.note{{color:#536579}}.lead{{border-left:5px solid #397eae}}img{{width:100%;height:auto}}figure{{margin:22px 0}}a{{color:#2166a1}}code{{overflow-wrap:anywhere}}</style></head><body><main>
<h1>病灶识别：V6 统一输入的第一轮比较</h1>
<p class="note">基础任务保持冻结。本页将图像级异常筛查、像素级病灶定位和模型融合分开报告。</p>
<section class="lead"><p>按两种来源开发 AUC 的平均值选择：<strong>{LABELS[winner]}</strong>。开发平均 AUC={winner_dev:.4f}；RFMiD 本轮留出 AUC={winner_test['auc']:.4f}，图像 bootstrap 95%区间 [{ci['lower']:.4f}, {ci['upper']:.4f}]。</p>
<p>留出集检出率={percent(winner_test['sensitivity'])}，正常图判对率={percent(winner_test['specificity'])}。选择在读取留出结果之前锁定；不根据留出结果重新选模型。</p>
<p class="note">这是课程实验结果，不能解释为疾病诊断能力。样本有限，区间较宽时不应把小幅排名差异当作稳定优势。</p></section>
<section><h2>数据与评价口径</h2><p>本轮拟合：正常124张、异常124张；正常校准64张；开发126张。开发集中 IDRiD、RFMiD 各自都有正常与异常，主指标取两种来源内 AUC 的平均值。</p>
<p>候选方法共用同一 V6 预处理。图像分数取有效像素最高1%的均值，用各方法正常校准像素 q99.5 缩放；图像异常阈值只取正常校准图像分数 q95。像素阈值与整图阈值分开。位置残差归一化另将64张正常校准池分成32张正常参考与32张阈值校准，两部分互不重叠。</p>
<p>源图保真 PCA 借鉴 V6 拓展流程，在共同正常拟合集重新学习背景与校准尺度，读取 V6 修正后的血管掩膜；它不是原成品权重的直接成绩。原始 V6 拓展权重仍保留存档。</p>
<p>已保守排除 {len(protocol['screening']['exclusions'])} 个近重复或潜在重叠版本，并筛查已知 V6 出血训练照片对应关系。照片签名不能保证发现所有裁剪变体，部分HE对应仅为近邻筛查，无患者ID；IDRiD存在历史使用，不能称为全系统全新盲测。RFMiD留出为本轮未参与训练、校准与选型的内部留出，也保留历史使用披露。</p>
<p><a href="protocol_v2.json">数据协议</a> · <a href="selection_lock.json">测试前选择锁定</a> · <a href="uncertainty.json">不确定性估计</a></p></section>
<section><h2>图像级异常筛查</h2><p class="note">AUC越大，正常/异常排序越好；它不是准确率。★是开发集预先选定方案，留出列仅用于检验。</p><div class="table"><table><thead><tr><th>方法</th><th>开发 IDRiD AUC</th><th>开发 RFMiD AUC</th><th>开发平均 AUC</th><th>留出 RFMiD AUC</th><th>留出检出率</th><th>留出正常判对率</th></tr></thead><tbody>{''.join(image_rows)}</tbody></table></div></section>
<section><h2>每一步的贡献</h2><p>数据划分、基础输入和训练样本数同时改变，因此本轮分数不能直接减去旧396张开发集分数。主成分上限对照使用相同本轮图像与校准规则；位置归一化再使用独立正常参考学习每个位置的常见残差和波动，保持PCA96背景权重固定。</p><div class="table"><table><thead><tr><th>变化</th><th>原开发平均AUC</th><th>新开发平均AUC</th><th>变化</th></tr></thead><tbody>{''.join(rank_rows)}</tbody></table></div>
<p>论文4同一模型、同一开发图：沿用“出现任意异常像素即整图异常”时，检出率={percent(old_sens)}、正常判对率={percent(old_spec)}；改用正常图校准的图像阈值后，分别为 {percent(new_p4['sensitivity'])}、{percent(new_p4['specificity'])}。这是判定规则对工作点的影响，不能单独提高既定分数的AUC。</p>
<p>融合只使用正常校准分数进行标准化，再取等权均值或最大值；未使用开发标签拟合权重。融合收益和退化均保留在上表。</p></section>
<section><h2>融合分支的开发集诊断</h2><p>保持本轮分数和标准化尺度固定，每次去掉一个分支。贡献列为“完整融合AUC减去删除后的AUC”，正值表示该分支在这一开发集提供了增益。这是分数删除分析，不用于更改已经锁定的模型。</p><div class="table"><table><thead><tr><th>删除项</th><th>删除后开发平均AUC</th><th>完整融合中的贡献</th></tr></thead><tbody>{branch_rows}</tbody></table></div></section>
<section><h2>27张历史病灶图：实际定位效果</h2><p>评估域是整张有效视野。ROI未覆盖到的病灶也计漏检。原生列保留各方法后处理；统一阈值列均使用正常校准像素 q99.5。真值为可用 MA/HE/EX/SE 标注并集，缺失类别不计入该类召回。</p><div class="table"><table><thead><tr><th>方法</th><th>原生宏平均Dice</th><th>原生召回率</th><th>原生精确率</th><th>统一阈值Dice</th><th>分析视野覆盖</th></tr></thead><tbody>{''.join(pixel_rows)}</tbody></table></div>
<p class="note">图像分数融合没有产生新的像素掩膜，因此不填入病灶Dice。HE是出血专门分支，不能把它对其他病灶的遗漏解释为病种分类结果。本27图为历史材料，本轮未用于选型，仍不称为全新独立盲测。</p></section>
<section><h2>保留失败案例</h2><p>以下展示开发AUC最高、且能够输出像素掩膜的方法“{LABELS[gallery_method]}”在历史病灶图上的三个低Dice案例，用于观察误报和漏检；不依据这些图调整本轮模型或阈值。</p>{gallery}</section>
<section><h2>复现与局限</h2><p>基础版本：<a href="../basic_v6/frozen_manifest.json">V6 冻结清单</a>。所有候选在本轮共同拟合/校准集合上学习；固定HE权重的监督来源单列。论文3达到100轮上限，未达到既定收敛标准；其分数按实际状态记录。</p>
<p><a href="evaluation_round1/summary.json">开发统计</a> · <a href="evaluation_holdout/summary.json">RFMiD留出统计</a> · <a href="lesion_benchmark_round1/summary.json">病灶定位统计</a> · <a href="image_summary.csv">图像级汇总CSV</a> · <a href="contributions.json">单项贡献</a></p>
<p><a href="predict.py">原图检测入口</a> · <a href="新图检测说明.txt">新图检测说明</a> · <a href="inference_verification.json">原图端到端核验</a></p>
<p>复现入口：run_round1.py；提高维度对照与锁定测试：run_rank_ablation.py。准备、训练、校准和评价均可从各自文件记录恢复。后续改进应继续用开发集，已查看的留出成绩应保留披露。</p></section>
</main></body></html>'''
    (ROOT / "index.html").write_text(output, encoding="utf8")
    lines = ["V6统一输入的病灶拓展第一轮结果", "", f"开发集选择：{LABELS[winner]}",
             f"开发平均AUC：{winner_dev:.4f}", f"RFMiD本轮留出AUC：{winner_test['auc']:.4f}",
             f"RFMiD留出检出率：{percent(winner_test['sensitivity'])}；正常判对率：{percent(winner_test['specificity'])}",
             "", "所有新背景模型共用124正常拟合、124异常拟合（仅论文3使用）、64正常校准、126开发图。",
             "基础部分使用冻结V6，没有比较或改动历史基础版本。",
             "各来源单独计分，图像级判决不再使用任意一个异常像素即异常。",
             "病灶像素结果与图像级筛查分开，图像分数融合不冒充病灶掩膜提升。",
             "旧成绩与本轮数据划分不同，不能直接相减宣称提升。",
             "RFMiD留出仅用于本轮锁定测试，保留历史使用披露；27张病灶图是历史材料。",
             "论文3在100轮时未达到既定收敛标准；小规模排名不能直接证明泛化最优。", "", "详细结果：index.html"]
    (ROOT / "本轮结果.txt").write_text("\n".join(lines), encoding="utf8")
    print("REPORT", ROOT / "index.html", flush=True)


if __name__ == "__main__":
    main()
