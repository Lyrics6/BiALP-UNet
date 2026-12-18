from evidence import *
import base64
def main():
    t=get(OUT/'results.json')
    names={'auto':'自动修正','previous':'上一版','proposed':'含两个复核点的试算'}
    images={r['sha']:r for r in info()}
    predictions=get(OUT/'predictions.json')['rows']
    assert t['prediction_sha256']==sha(OUT/'predictions.json')
    summary=t['summary']
    def table(cols,rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    panels=[]
    numbers=[]
    for r in sorted(t['hard_cases'],key=lambda r:-r['previous']):
        id=r['id'][-3:]
        a=predictions[r['photo']]
        f=Path(images[r['photo']]['file'])
        assert sha(f)==r['photo']
        raw=base64.b64encode(f.read_bytes()).decode()
        x,y=r['truth_x'],r['truth_y']
        auto=r['status']=='automatic'
        label='自动修正' if auto else '仅供复核'
        color='#ffa84c' if auto else '#ff89ec'
        numbers.append([id,f"{r['previous']:.2f}",f"{r['auto']:.2f}",f"{r['proposed']:.2f}",f"{5*r['proposed']/r['limit']:.2f}%",label])
        oldx,oldy=a['previous']
        posx,posy=a['proposed']
        left,top=round((x+oldx)*.5-625),round((y+oldy)*.5-430)
        chart=f'''<details {'open' if id=='115' else ''}><summary>{id}　{label}　<span>{r['previous']:.2f} → {r['proposed']:.2f} px</span></summary>
<div class="legend"><b style="color:#65ee95">＋ 人工点</b><b style="color:#62dbff">○ 上一版</b><b style="color:{color}">◇ {label}</b>
<button onclick="zoom(this)">看全图</button><button onclick="layers(this)">看三路估计</button></div>
<svg viewBox="{left} {top} 1250 860" data-small="{left} {top} 1250 860" xmlns="http://www.w3.org/2000/svg">
<image width="4288" height="2848" href="data:image/jpeg;base64,{raw}"/>
<g fill="none" stroke="#51ff84" stroke-width="4"><circle cx="{x}" cy="{y}" r="{r['limit']}" stroke-dasharray="11 10"/>
<path d="M{x-22} {y}h44 M{x} {y-22}v44" stroke="#103320" stroke-width="11"/><path d="M{x-22} {y}h44 M{x} {y-22}v44"/>
<circle cx="{oldx}" cy="{oldy}" r="20" stroke="#043650" stroke-width="11"/><circle cx="{oldx}" cy="{oldy}" r="20" stroke="#30deff" stroke-width="6"/>
<path d="M{posx} {posy-23}l23 23 -23 23 -23 -23z" stroke="#351a14" stroke-width="12"/>
<path d="M{posx} {posy-23}l23 23 -23 23 -23 -23z" stroke="{color}" stroke-width="6"/></g>
<g class="extra" style="display:none">'''
        for code,key in [('N','neural'),('D','disc_prior'),('V','vascular')]:
            xx,yy=a[key]
            chart+=f'<circle cx="{xx}" cy="{yy}" r="9" fill="#fff" stroke="#162533" stroke-width="4"/><text x="{xx+14}" y="{yy-8}" font-size="29" font-weight="bold" fill="#fff" stroke="#14202d" stroke-width="6" paint-order="stroke">{code}</text>'
        chart+=f'''</g></svg><p>上一版 ({oldx:.1f}, {oldy:.1f})　{label} ({posx:.1f}, {posy:.1f})　人工点 ({x:.0f}, {y:.0f})</p>
<p>网络 N、视盘 D、血管 V 的权重依次为 {' / '.join(f'{k:.0%}' for k in a['weights'])}。{'三路方向一致，采用融合点。' if auto else '证据冲突，自动流程保留原点。图中菱形只供复核。'}</p></details>'''
        panels.append(chart)
    totals=[]
    for k in ['previous','auto','proposed']:
        stats=summary['all'][k]
        totals.append([names[k],f"{summary['failures'][k]['mean']:.2f}",f"{stats['mean']:.2f}",f"{stats['maximum']:.2f}",f"{stats['passed']} / 408",summary['remaining'][k]['worsened']])
    html=f'''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第一阶段 · 黄斑中心纠偏</title><style>
body{{font:16px/1.7 "Microsoft YaHei",sans-serif;background:#f1f5f7;color:#142d3f;margin:0}}main{{max-width:1010px;margin:20px auto;padding:0 14px}}
header,section,details{{background:white;padding:18px 24px;border-radius:14px;margin:14px 0}}header,details{{background:#132c3d;color:white}}header small,span{{color:#93e9dc}}h1,h2,p{{margin:.4em 0}}h1{{font-size:26px}}h2{{font-size:20px}}small{{color:#4c6573}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap}}td,th{{text-align:right;padding:9px;border-bottom:1px solid #d4e2e8}}td:first-child,th:first-child{{text-align:left}}th{{background:#e8f4f4}}a{{color:#006860}}button,summary{{cursor:pointer}}button{{color:white;border:1px solid #678494;background:#284659;border-radius:5px;padding:7px 12px}}.legend{{margin:12px 0;display:flex;gap:14px;flex-wrap:wrap}}svg{{width:100%;display:block}}details p{{font-size:14px}}summary{{font-size:18px;font-weight:bold}}
</style><script>
function zoom(btn){{const svg=btn.closest('details').querySelector('svg'),full=btn.innerText==='看全图';svg.setAttribute('viewBox',full?'0 0 4288 2848':svg.dataset.small);btn.innerText=full?'看局部':'看全图'}}
function layers(btn){{const g=btn.closest('details').querySelector('.extra'),v=g.style.display==='none';g.style.display=v?'':'none';btn.innerText=v?'隐藏三路估计':'看三路估计'}}
</script><main><header><small>数字图像处理 · 第一阶段　/　2026-12-13</small>
<h1>五张黄斑大偏差图，三张自动改点，两张待复核</h1>
<p>408 张去重照片中，原本达标的 403 张坐标全部保持不变。新规则自动修正 022、035、115，081 和 089 的备选点单独保存。</p></header>
<section><h2>逐图复核</h2>{table(['编号','上一版 px','自动结果 px','融合建议 px','建议误差 / 视野直径','处理'],numbers)}
<p>每张图的 5% 视野直径约为 142.11 像素。人工点周围的绿色虚线圆表示此范围。展开图片可查看原图和各路建议点。误差按原图坐标计算。</p></section>
{''.join(panels)}
<section><h2>对其余图像的影响</h2>{table(['版本','五张平均 px','全量平均 px','最大误差 px','达标数','其余图变差数'],totals)}
<p>原有第一阶段判断为低风险的 369 张保留原点。39 张高风险图中，其余 34 张也未移动。视盘输出与上一版相同。上一版指已应用第一轮质量检查的坐标。</p>
<p>固定五张及同一决策分支，对比备选点的平均误差。仅使用网络坐标为 {summary['failures']['network_only']['mean']:.2f} px，加视盘约束为 {summary['failures']['network_od']['mean']:.2f} px，再加入血管分布为 {summary['failures']['proposed']['mean']:.2f} px。固定分支仍使用了结构信息，不能据此分离各模块的独立贡献。</p></section>
<section><h2>为什么保留两张复核图</h2>
<p>081 的备用网络与两种结构估计方向相反，血管信号稀少。089 的两种结构估计彼此较接近，但和网络的位移方向不一致。两张图的建议点都更靠近人工点，不过新图上没有人工点来判定哪个估计正确。</p>
<p>五张均未通过旧的直接血管弓拟合检查。本次以视盘为原点，使用视盘两侧及上下弓区的粗血管密度分布，借助 369 张较稳定的网络预测拟合位置关联。视盘分支结合了既有解剖先验和视盘在画面中的位置。神经网络分支引入两个已训练的混合模型和一个外部训练模型，均做五视图复核。</p>
<p>这五个案例的误差和部分人工坐标在设计规则前已经看过，且已有网络训练池与这些图片重叠。规则在这批图上开发，没有使用文件编号或人工点决定是否改点。27 组阈值扰动中，7 组会让原本达标图的误差增大，自动结果均未新增超限图。需要另取新图验证。</p>
<p><a href="comparison.csv">408 张逐图数据</a>　<a href="results.json">统计与阈值检查</a>　<a href="verified.json">原图复跑核查</a>　<a href="README.md">运行说明</a></p></section></main></html>'''
    (OUT/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':main()
