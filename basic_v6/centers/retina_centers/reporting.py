from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from .detector import DetectionResult, write_image, METHOD_NAME, METHOD_VERSION
from .position_prior import MODEL_PATH
from .triple import TRIPLE_MODEL_PATH


def overlay(image: np.ndarray, result: DetectionResult, truth: dict | None = None) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1., 1200 / max(w, h))
    canvas = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(canvas, 0, 64, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    points = [("OD", result.od_center, (0, 220, 255)), ("Fovea", result.fovea_center, (255, 220, 0))]
    for name, point, color in points:
        pos = tuple(round(v * scale) for v in point)
        cv2.drawMarker(canvas, pos, color, cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
        cv2.circle(canvas, pos, 12, color, 1, cv2.LINE_AA)
        x = min(max(pos[0] + 15, 5), canvas.shape[1] - 80)
        y = min(max(pos[1] - 12, 20), round(h * scale) - 5)
        cv2.putText(canvas, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
    if truth is not None:
        for key in ["od", "fovea"]:
            pt = (float(truth[f"{key}_x"]), float(truth[f"{key}_y"]))
            pos = tuple(round(v * scale) for v in pt)
            pred = result.od_center if key == "od" else result.fovea_center
            pp = tuple(round(v * scale) for v in pred)
            cv2.line(canvas, pos, pp, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.drawMarker(canvas, pos, (70, 255, 70), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    y0 = canvas.shape[0] - 42
    legend = "Predicted: yellow OD / cyan Fovea"
    if truth is not None:
        legend += "; green +: annotation"
    cv2.putText(canvas, legend, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, .50, (240, 240, 240), 1, cv2.LINE_AA)
    status = "Review suggested: " + ", ".join(result.review_reasons) if result.review_reasons else "Image coordinates: original resolution, zero-based (x, y)"
    cv2.putText(canvas, status, (12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, .46, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def save_debug(output: Path, name: str, debug: dict) -> None:
    small = debug["image"]
    for key in ["od_response", "fovea_response", "fovea_prior", "vessel_response", "thick_vessel_response", "bright_region_response"]:
        response = debug[key]
        valid = response >= 0
        heat = cv2.applyColorMap(np.uint8(np.clip(response, 0, 1) * 255), cv2.COLORMAP_TURBO)
        heat[~valid] = 0
        mixed = cv2.addWeighted(small, .45, heat, .55, 0)
        caption = np.full((32, small.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(caption, key + " (heuristic response)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
        write_image(output / "heatmaps" / f"{name}_{key}.jpg", np.vstack([mixed, caption]))
    write_image(output / "heatmaps" / f"{name}_field_mask.png", np.uint8(debug["field_mask"]) * 255)
    if 'arcade_fit' in debug:
        fit=debug['arcade_fit']
        fit_metadata=dict(fit,coordinate_space='od_center and expected_point: working-image x,y pixels; branch points and coefficients: temporal (u,v) coordinates in units of retinal radius')
        (output/'heatmaps'/f'{name}_arcade_fit.json').write_text(json.dumps(fit_metadata,indent=2,allow_nan=False),encoding='utf8')
        canvas=small.copy();ox,oy=fit['od_center'];radius=fit['radius'];side=fit['side']
        for key,color in [('upper_coefficients',(0,230,255)),('lower_coefficients',(0,150,255)),('axis_coefficients',(255,255,255))]:
            if key not in fit:continue
            u=np.linspace(-.05 if key=='axis_coefficients' else .20,1.30,120);v=np.polynomial.polynomial.polyval(u,fit[key])
            points=np.int32(np.stack([ox+side*radius*u,oy+radius*v],axis=1))
            cv2.polylines(canvas,[points],False,color if fit['applied'] else (145,145,145),2,cv2.LINE_AA)
        baseline=(round(ox+side*radius*.90),round(oy+radius*.10))
        cv2.drawMarker(canvas,baseline,(255,80,230),cv2.MARKER_CROSS,14,2)
        p=tuple(round(v) for v in fit['expected_point'])
        cv2.drawMarker(canvas,p,(255,220,0),cv2.MARKER_TILTED_CROSS,18,2)
        caption=np.full((74,small.shape[1],3),24,np.uint8)
        text=f"Arcade applied={fit['applied']}  angle used={fit['angle_used_degrees']:.2f} deg"
        cv2.putText(caption,text,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.47,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(caption,'Yellow/orange: branches; white: fitted axis; gray: rejected fit',(8,43),cv2.FONT_HERSHEY_SIMPLEX,.43,(220,220,220),1,cv2.LINE_AA)
        cv2.putText(caption,'Magenta +: baseline prior; cyan x: active prior (not annotations)',(8,64),cv2.FONT_HERSHEY_SIMPLEX,.43,(220,220,220),1,cv2.LINE_AA)
        write_image(output/'heatmaps'/f'{name}_arcades.jpg',np.vstack([canvas,caption]))
    if "od_candidates" in debug:
        candidates = debug["od_candidates"]
        (output / "heatmaps" / f"{name}_od_candidates.json").write_text(
            json.dumps({"coordinate_space": "internal working image, zero-based x,y",
                        "image_size": [small.shape[1], small.shape[0]],
                        "candidates": candidates}, indent=2, allow_nan=False), encoding="utf8")
        canvas = cv2.copyMakeBorder(small, 0, 0, 0, 350, cv2.BORDER_CONSTANT, value=(24,24,24))
        panel_x = small.shape[1]+14
        cv2.putText(canvas, 'Distinct optic-disc candidates', (panel_x,30), cv2.FONT_HERSHEY_SIMPLEX, .52, (245,245,245), 1, cv2.LINE_AA)
        shown = []
        for rank, candidate in enumerate(candidates):
            if any(np.hypot(candidate['x']-c['x'], candidate['y']-c['y']) < min(small.shape[:2])*.10 for c in shown):
                continue
            i = len(shown)
            shown.append(candidate)
            center = (round(candidate['x']), round(candidate['y']))
            cv2.circle(canvas, center, round(candidate['radius']), (0,220,255) if i==0 else (180,180,180), 1, cv2.LINE_AA)
            cv2.putText(canvas, f'#{rank+1}', center, cv2.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(canvas, f'#{rank+1}', center, cv2.FONT_HERSHEY_SIMPLEX, .48, (245,245,245), 1, cv2.LINE_AA)
            labels = [f"#{rank+1} score={candidate['score']:.3f}",
                      f"shape={candidate['shape']:.2f} thick={candidate.get('thick_region_support',0):.2f}",
                      f"edge={candidate['edge']:.2f} bright={candidate['brightness']:.2f}"]
            for j, label in enumerate(labels):
                cv2.putText(canvas, label, (panel_x,65+i*68+j*18), cv2.FONT_HERSHEY_SIMPLEX, .43,
                            (0,220,255) if i==0 else (220,220,220), 1, cv2.LINE_AA)
            if len(shown) == 6:
                break
        write_image(output / "heatmaps" / f"{name}_od_candidates.jpg", canvas)
    if "thick_vessel_tangent_x" in debug:
        strength = debug["thick_vessel_response"]
        canvas = small.copy()
        # Grid sampling keeps the orientation overlay legible at working size.
        for y in range(6, small.shape[0]-6, 9):
            for x in range(6, small.shape[1]-6, 9):
                if strength[y,x] < .35:
                    continue
                tx, ty = debug['thick_vessel_tangent_x'][y,x], debug['thick_vessel_tangent_y'][y,x]
                a, b = (round(x-5*tx),round(y-5*ty)),(round(x+5*tx),round(y+5*ty))
                cv2.line(canvas,a,b,(255,230,40),1,cv2.LINE_AA)
        write_image(output / "heatmaps" / f"{name}_thick_vessel_directions.jpg", canvas)
    if 'position_adjustment' in debug:
        meta=debug['position_adjustment']
        (output/'heatmaps'/f'{name}_position_adjustment.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
        fine=debug.get('fine_localization',{})
        if 'patch' in fine:
            patch=fine['patch'].copy();detail=meta['refinement']
            left,top,_,_=detail['crop_bounds'];sx,sy=detail['patch_scale']
            for point,color,marker in [(detail['coarse_point'],(255,80,230),cv2.MARKER_CROSS),
                                        (detail['point'],(255,220,0),cv2.MARKER_TILTED_CROSS)]:
                pos=(round((point[0]-left+.5)/sx-.5),round((point[1]-top+.5)/sy-.5))
                cv2.drawMarker(patch,pos,color,marker,19,2,cv2.LINE_AA)
            caption=np.full((44,patch.shape[1],3),24,np.uint8)
            cv2.putText(caption,f"Fine stage applied={detail['applied']}; movement={detail['movement_px']:.1f}px",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(caption,'Magenta +: input; cyan x: output; no annotations',(8,39),cv2.FONT_HERSHEY_SIMPLEX,.42,(220,220,220),1,cv2.LINE_AA)
            write_image(output/'heatmaps'/f'{name}_fine_crop.jpg',np.vstack([patch,caption]))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # Keep the schema identical for successful and failed samples.
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def error_statistics(rows: list[dict], key: str) -> dict:
    good = [row for row in rows if row.get("status") == "ok"]
    errors = np.array([row[f"{key}_error_px"] for row in good], dtype=float)
    fov_errors = np.array([row[f"{key}_error_fov"] for row in good], dtype=float)
    diagonal_errors = np.array([row[f"{key}_error_diagonal"] for row in good], dtype=float)
    return {
        "valid_count": len(good),
        "mean_px": float(errors.mean()) if len(errors) else None,
        "median_px": float(np.median(errors)) if len(errors) else None,
        "p90_px": float(np.percentile(errors, 90)) if len(errors) else None,
        "max_px": float(errors.max()) if len(errors) else None,
        "mean_fov": float(fov_errors.mean()) if len(errors) else None,
        "mean_diagonal": float(diagonal_errors.mean()) if len(errors) else None,
        # Failed detections remain in the denominator of success rates.
        **{f"success_at_{threshold:.2f}_fov": float(np.count_nonzero(fov_errors <= threshold) / len(rows))
           for threshold in [.02, .05, .10]},
    }


def write_evaluation_report(output: Path, rows: list[dict], *, split: str, seconds: float, source: Path, max_dimension: int, fovea_method: str = 'baseline', reused_upstream: str | None = None, elapsed_scope: str = 'single_method') -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info_path = source.parent / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf8")) if info_path.exists() else {}
    is_local_idrid = info.get("split_seed") == 2026 and info.get("images") == 413
    position_model_path=TRIPLE_MODEL_PATH if fovea_method=='triple' else MODEL_PATH
    dataset_label = "Local IDRiD" if is_local_idrid else "Annotated images"
    provenance = (f"使用教师提供的 IDRiD training 数据包自行划分。原划分为 {info['development']} 张开发图和 {info['validation']} 张验证图。验证图旧版结果已经查看，本次改进后的评估属于回归对比，不能视为全新未见测试。外部大数据集测试尚未开展。"
                  if is_local_idrid else "使用所指定 CSV 中的图像和中心标注；该数据的来源与划分由调用者指定。")
    if is_local_idrid and split=='development':
        provenance+=' 本页是开发子集的已拟合模型输出，不是折外成绩；用于选型的五折折外成绩见对应模型 JSON 和单项对照报告。'
    if reused_upstream:
        provenance+=' 本页复用已保存的上游视盘与粗黄斑输出，后续定位调用与正式检测相同的函数。'
        if elapsed_scope=='joint_three_variants_with_overlays':
            provenance+=' 计时是三种方案及图片输出的合计，不能用于单方案速度比较。'
        else:
            provenance+=' 计时仅包含后续定位及图片输出，不包含上游定位。'
    summary = {
        "method": METHOD_NAME+': '+fovea_method, "method_version": METHOD_VERSION,
        "fovea_method": fovea_method,
        "arcade_applied_count": sum(str(r.get('arcade_applied','')).lower() in {'true','1'} for r in rows),
        "calibration_applied_count": sum(str(r.get('calibration_applied','')).lower() in {'true','1'} for r in rows),
        "refinement_applied_count": sum(str(r.get('refinement_applied','')).lower() in {'true','1'} for r in rows),
        "detector_sha256": hashlib.sha256(Path(__file__).with_name("detector.py").read_bytes()).hexdigest(),
        "structure_sha256": hashlib.sha256(Path(__file__).with_name("structure.py").read_bytes()).hexdigest(),
        "thick_vessels_sha256": hashlib.sha256(Path(__file__).with_name("thick_vessels.py").read_bytes()).hexdigest(),
        "arcades_sha256": hashlib.sha256(Path(__file__).with_name("arcades.py").read_bytes()).hexdigest(),
        "fovea_sha256": hashlib.sha256(Path(__file__).with_name("fovea.py").read_bytes()).hexdigest(),
        "position_prior_sha256": hashlib.sha256(Path(__file__).with_name("position_prior.py").read_bytes()).hexdigest(),
        "fine_localization_sha256": hashlib.sha256(Path(__file__).with_name("fine_localization.py").read_bytes()).hexdigest(),
        "postprocess_sha256": hashlib.sha256(Path(__file__).with_name("postprocess.py").read_bytes()).hexdigest(),
        "position_model_sha256": hashlib.sha256(position_model_path.read_bytes()).hexdigest() if position_model_path.exists() else None,
        "triple_wrapper_sha256": hashlib.sha256(Path(__file__).with_name('triple.py').read_bytes()).hexdigest() if fovea_method=='triple' else None,
        "position_model_training_split": 'development' if fovea_method in {'learned','refine','combined','triple'} else None,
        "evaluation_role": ("development_fit_or_selection" if split=='development' else "regression_after_review") if is_local_idrid else "caller_supplied",
        "reused_upstream_predictions": reused_upstream,
        "elapsed_seconds_scope": elapsed_scope,
        "annotation_source": str(source.resolve()), "split": split, "max_dimension": max_dimension,
        "samples": len(rows), "successful": sum(r["status"] == "ok" for r in rows),
        "failed": sum(r["status"] != "ok" for r in rows),
        "review_suggested": sum(bool(r.get("review_reasons")) for r in rows),
        "elapsed_seconds": seconds, "od": error_statistics(rows, "od"),
        "fovea": error_statistics(rows, "fovea"),
        "dataset_info": info,
        "notes": [f"Local development/validation split of the supplied IDRiD training archive; previous validation results were reviewed, so {METHOD_VERSION} is a regression comparison, not an unseen external test." if is_local_idrid else "Dataset provenance and partition are supplied by the caller.",
                  "Pixels are measured at original resolution. FOV diameter is estimated from the visible retinal field.",
                  "Original annotation numbers are used without guessing a 0/1-based offset.",
                  "Response scores are not probabilities; no confidence calibration was performed.",
                  "Success thresholds are project-defined, not official dataset metrics."]}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    good = [row for row in rows if row["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, color, label in [("od", "#d39b00", "Optic disc"), ("fovea", "#168caa", "Fovea")]:
        e = np.sort([r[f"{key}_error_px"] for r in good])
        ef = np.sort([r[f"{key}_error_fov"] * 100 for r in good])
        axes[0].plot(e, np.arange(1, len(e)+1)/len(rows)*100, color=color, label=label)
        axes[1].plot(ef, np.arange(1, len(e)+1)/len(rows)*100, color=color, label=label)
    for ax in axes:
        ax.set_ylabel("Samples within threshold (%)")
        ax.set_ylim(0, 101)
        ax.grid(alpha=.22)
        ax.legend()
    axes[0].set_xlabel("Localization error (original pixels)")
    axes[1].set_xlabel("Localization error (% of estimated FOV diameter)")
    fig.suptitle(f"{dataset_label} {split} / N={len(rows)}")
    fig.tight_layout()
    fig.savefig(output / "error_distribution.png", dpi=160)
    plt.close(fig)
    worst = sorted(good, key=lambda r: max(r["od_error_fov"], r["fovea_error_fov"]), reverse=True)[:12]
    lines = ["# 视盘与黄斑中心检测：本地评估", "",
             f"数据范围：`{split}`，共 {len(rows)} 张，成功输出 {summary['successful']} 张，处理失败 {summary['failed']} 张。",
             provenance, "",
             "| 中心 | 平均误差 px | 中位误差 px | P90 px | ≤2% FOV | ≤5% FOV |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, label in [("od", "视盘"), ("fovea", "黄斑")]:
        s = summary[key]
        def fmt(v): return f"{v:.2f}" if v is not None else "无有效结果"
        lines.append(f"| {label} | {fmt(s['mean_px'])} | {fmt(s['median_px'])} | {fmt(s['p90_px'])} | {s['success_at_0.02_fov']:.1%} | {s['success_at_0.05_fov']:.1%} |")
    lines += ["", "## 指标与坐标", "",
              "误差为预测点与人工点的欧氏距离。CSV 同时给出原图像素误差、除以原图对角线的误差、除以估计视野直径 FOV 的误差。",
              "FOV 阈值是本项目自定义指标。均值仅对有效输出计算，成功率分母包含全部样本和处理失败。",
              "预测点采用原图左上角为原点的零基 (x,y)。标注数值直接保留原 CSV，没有猜测其零/一基约定。",
              "", "## 算法与适用边界", "",
              "提取多个亮区候选，结合类圆/椭圆程度、尺度、环周亮度变化及血管方向汇聚评分定位视盘。局部一致时融合亮区质心细化中心。",
              "新版用多尺度暗线与双侧亮度检查提取粗血管，抑制亮斑单侧边缘；比较径向一致性、方向多样性、角度覆盖和有效支撑量，并在一个视盘大小的邻域汇聚证据。没有足够血管证据时回退外观评分。候选提议区与中心细化的有效视野分别处理，避免边界被错误扣分。",
              "黄斑在视盘朝向图像中心的一侧搜索；若期望位置附近有明显亮区干扰，在辅助图上抑制亮区并提高位置先验权重。类圆形黄色亮区用于辅助识别视盘，不能直接当作黄斑。响应图不是概率。",
              f"本次黄斑模式：{fovea_method}。arcade 模式在上下血管弓均有可靠支撑时，以视盘附近的血管起点约束中轴，并保守旋转预期点、位置评分和搜索区域；证据不完整则回退 v3 规则。baseline 模式保持 v3 规则。",
              "learned 模式用 83 张开发图训练的小型相对位置回归对图像候选做有限校正；refine 模式在原图局部裁剪中检查多尺度暗区中心；combined 先校正再精定位。校正模型及参数仅由开发集确定，330 张图用于回归对比。",
              "triple 可选实验先通过血管弓调整粗定位，再做位置校正和原图精定位，即优先1＋2＋3；方向证据不足时，粗定位回退原规则。它不改变默认 combined。",
              "严重病变、强反光、视盘遮挡，以及与常规后极部眼底图不同的拍摄视野可能破坏这些假设。",
              "视盘误检会传递到黄斑定位。自动复核提示不能保证覆盖全部错误，不能直接当作可靠性判定。",
              "", "## 误差较大的样本（自动排序，需人工解释）", "",
              "| 图像 | 视盘误差 px | 黄斑误差 px | 标记图 |", "|---|---:|---:|---|"]
    for r in worst:
        lines.append(f"| {r['image_id']} | {r['od_error_px']:.1f} | {r['fovea_error_px']:.1f} | [查看]({r['overlay_path']}) |")
    lines += ["", "![误差累计分布](error_distribution.png)", "",
              "逐图坐标及真值见 predictions.csv；原始结构化结果见 predictions.jsonl；复核页面见 index.html。",
              f"本次用时 {seconds:.1f} 秒（包含读取和输出图片，随设备而变化）。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf8")
    cards = []
    for r in worst:
        name = html.escape(r["image_id"])
        rel = html.escape(r["overlay_path"], quote=True)
        cards.append(f'<figure><a href="{rel}"><img loading="lazy" src="{rel}"></a><figcaption>{name}：视盘 {r["od_error_px"]:.1f}px / 黄斑 {r["fovea_error_px"]:.1f}px</figcaption></figure>')
    table = []
    for r in rows:
        name = html.escape(r["image_id"])
        link = html.escape(r.get("overlay_path", ""), quote=True)
        od = f'{r["od_error_px"]:.1f}' if r["status"] == "ok" else "-"
        fv = f'{r["fovea_error_px"]:.1f}' if r["status"] == "ok" else "-"
        reason = html.escape(r.get("review_reasons", "") or r.get("error", ""))
        table.append(f'<tr><td><a href="{link}">{name}</a></td><td>{od}</td><td>{fv}</td><td>{reason}</td></tr>')
    metrics = "".join(f'<tr><td>{label}</td><td>{summary[k]["mean_px"]:.2f}</td><td>{summary[k]["median_px"]:.2f}</td><td>{summary[k]["success_at_0.05_fov"]:.1%}</td></tr>'
                      for k, label in [("od", "视盘"), ("fovea", "黄斑")] if summary[k]["mean_px"] is not None)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>中心检测评估</title>
<style>body{{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1200px;margin:36px auto;padding:0 24px;color:#243044}}h1{{font-size:30px}}a{{color:#126c91}}table{{border-collapse:collapse;width:100%;margin:24px 0}}td,th{{text-align:left;border-bottom:1px solid #ddd;padding:9px}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:20px}}figure{{margin:0}}img{{max-width:100%}}figcaption{{font-size:14px}}small{{color:#555}}</style>
<h1>视盘中心与黄斑中心检测</h1><p>本地 {html.escape(split)} 集：{len(rows)} 张。成功 {summary['successful']}，处理失败 {summary['failed']}。</p>
<p>{html.escape(provenance)}</p>
<table><tr><th>中心</th><th>平均误差 px</th><th>中位误差 px</th><th>误差 ≤5% FOV</th></tr>{metrics}</table>
<p>像素误差使用原始分辨率。FOV 为估计视野直径，阈值为项目自定义。预测：黄色 × 视盘、青色 × 黄斑；人工标注：绿色 +。</p>
<p><a href="predictions.csv">逐图坐标与误差 CSV</a> · <a href="summary.json">统计 JSON</a> · <a href="report.md">详细说明</a></p>
<img src="error_distribution.png" alt="定位误差累计分布"><h2>误差较大的样本</h2><p>按两中心中较大的 FOV 归一化误差排序，具体失败原因仍需人工判断。</p><div class="gallery">{''.join(cards)}</div>
<h2>全部样本</h2><small>复核提示来自图像响应，不是概率，也不能覆盖所有误检。</small><table><tr><th>图像 / 标记图</th><th>视盘误差 px</th><th>黄斑误差 px</th><th>复核提示</th></tr>{''.join(table)}</table></html>'''
    (output / "index.html").write_text(page, encoding="utf8")
    return summary
