import csv,json,html
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'results/real_v2'; analysis=base/'results/analysis_real_v2'
rows=list(csv.DictReader((root/'metrics.csv').open())); audit=json.loads((analysis/'audit.json').read_text())
methods=['l2','l1','huber']; objects=audit['test_objects']; by={(r['case'],r['method']):r for r in rows if r['split']=='test'}
agg=audit['aggregate']; cert={(r['object'],r['method']):r for r in audit['certificates']}
parts=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>COMP9602 真实数据结果与分析</title><style>body{max-width:1120px;margin:36px auto;padding:0 24px;font:17px/1.8 system-ui;color:#243440}h1,h2{color:#175569;line-height:1.4}h2{margin-top:2em}table{border-collapse:collapse;width:100%;margin:20px 0;font-size:15px}td,th{border:1px solid #cbd5dc;padding:9px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e9f3f6}.lead{padding:20px;background:#edf7f2;border-left:5px solid #398863}.caution{padding:18px;background:#fff4d8;border-left:5px solid #cd9636}img{width:100%;height:auto}small,.note{color:#586a75}a{color:#096d93}details{margin:18px 0;border:1px solid #d7e1e7;padding:12px}summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;background:#eff3f6;padding:18px}code{font-size:14px}.tablewrap{overflow-x:auto}</style></head><body>
<h1>真实数据实验：结果、可视化与结论</h1>
<p class="lead"><strong>任务已于2026-10-17 17:04:45结束（服务器记录）。</strong>14次验证、24次测试全部生成结果；从保存的法线重新计算MAE、中位数、P90与失败率，与原始CSV一致。当前建议以<strong>L1作为课程项目的主鲁棒方法</strong>：比L2更准确，全部达到求解容差；Huber效果相近，但部分像素未充分收敛。</p>
<p><a href="RUN_GUIDE.html">实现与运行说明</a> · <a href="../photometric_stereo_plan/COMP9602_鲁棒光度立体_完整项目计划.html">项目计划</a> · <a href="results/real_v2/metrics.csv">全部原始指标CSV</a> · <a href="results/analysis_real_v2/audit.json">独立重算与收敛审计JSON</a></p>
<h2>1. 比较协议与总体结果</h2><p>10个DiLiGenT物体中，ball与pot1用于验证，其余8个为保留测试物体。原分辨率512×612、96光照、已知光照方向、相同预处理、float64、同一mask。无空间正则、无训练。主指标先算每个物体的MAE，再对8物体等权平均，避免大物体主导结果。pot2的73个无效GT像素在三方法评测中统一排除；仍对完整物体mask求解。有效测试像素共304,391个。</p>
<div class="tablewrap"><table><tr><th>方法</th><th>宏平均MAE ↓</th><th>物体中位数均值 ↓</th><th>物体P90均值 ↓</th><th>&lt;11.25°比例均值 ↑</th><th>平均求解秒数 ↓</th><th>完全收敛物体</th></tr>''']
for m in methods:
 a=agg[m]; count=sum(cert[o,m]['converged'] for o in objects)
 parts.append(f'<tr><td>{m.upper()}</td><td>{a["mae"]:.4f}°</td><td>{a["median"]:.3f}°</td><td>{a["p90"]:.3f}°</td><td>{a["below_11.25"]*100:.2f}%</td><td>{a["seconds"]:.4f}</td><td>{count}/8</td></tr>')
parts.append('''</table></div><p>L1相对L2减少2.478°，即14.04%；Huber减少2.477°，即14.03%。三者预测失败率均为0。L1与Huber宏平均MAE仅差0.00124°，不能据此宣称L1在精度上显著优于Huber；逐物体两者法线预测之间的平均夹角约0.17–0.26°，也说明“平均误差几乎相同”不等于预测完全相同。</p>
<p class="note">时间来自单次V100S GPU0运行，包含chunk传输与证书检查，不含图像预处理，也未纳入伪逆预计算；没有重复计时。只能描述当前实现的记录：L2极快，ADMM求L1比当前Huber交替算法快。不能据此推断所有L1算法都比所有Huber算法快，或把时间视为端到端延迟。</p>
<img src="results/analysis_real_v2/overview.png" alt="逐物体误差与单次求解时间对比">
<h2>2. 每个测试物体的MAE</h2><table><tr><th>物体</th><th>L2</th><th>L1</th><th>Huber</th><th>L1相比L2降低</th></tr>''')
for o in objects:
 a=[float(by[o,m]['mae']) for m in methods]
 flag=' *' if not cert[o,'huber']['converged'] else ''
 parts.append(f'<tr><td>{o.removesuffix("PNG")}</td><td>{a[0]:.3f}°</td><td>{a[1]:.3f}°</td><td>{a[2]:.3f}°{flag}</td><td>{a[0]-a[1]:.3f}° / {(1-a[1]/a[0])*100:.1f}%</td></tr>')
parts.append('''</table><p>* 表示部分Huber像素达到迭代上限，尚未通过容差。L1和Huber均在全部8个物体的MAE上优于L2。reading收益最大：L1从19.12°降至13.17°，改善31.1%。但cow和harvest的鲁棒误差仍达23.79°和28.25°，所以“鲁棒回归有效”不能写成“表面法线已经准确恢复”。</p>
<h2>3. 收敛问题必须在报告中交代</h2><p class="caution">求解停止规则为逐像素归一化原始—对偶间隙≤10⁻⁴，最多30,000轮。L1测试全部通过；Huber有5/8个测试物体未完全通过，涉及172个像素（约有效测试像素的0.057%）。占比小不构成角度误差的严格上界，不能据此忽略对0.001°级方法比较的影响。</p>
<table><tr><th>Huber物体</th><th>未达标像素</th><th>最大归一化gap</th></tr>''')
for o in objects:
 c=cert[o,'huber']
 if not c['converged']: parts.append(f'<tr><td>{o.removesuffix("PNG")}</td><td>{c["unconverged_pixels"]}</td><td>{c["max_relative_gap"]:.6g}</td></tr>')
parts.append('''</table><p>验证集也有一个问题：η=0.01时，pot1的6个像素未通过容差，最大gap为6.35×10⁻⁴。因此最终阈值选择基于尚未完全收敛的验证结果，应标为待确认。下一步优先固定模型和阈值，使用更充分迭代或独立凸求解器核验这些子问题；保留当前结果，不在测试集重新调参。若完善求解后验证集排序变化，按原规则重新冻结参数，再完整重跑测试。</p>
<h2>4. 为什么Huber几乎等于L1？</h2><p>两验证物体选择η=0.01，这是候选集合{0.01,0.03,0.1,0.3,1.0}的最小值。Huber在|r|≤η时是平方损失，在更大残差处是线性损失；η越小，其行为越接近L1。数学上hη(r)/η随η→0趋近|r|。这与观察到的近似结果一致，但尚未统计每个残差处于哪一区间，不能把它当成唯一实证机制。</p>
<img src="results/analysis_real_v2/validation_eta.png" alt="验证集Huber阈值曲线"><p>候选范围内最小阈值表现最好，并不证明η=0.01是所有阈值中的最优点，也不构成测试集继续调参的理由。验证对象只有两个，参数选择的泛化仍有限。</p>
<h2>5. 可视化：同时展示收益与仍然失败的区域</h2><p>以下按物体mask边界裁剪，便于观察；没有重新求解或缩小评测区域。上排是GT与三种估计法线，下排是角误差。全部使用0–60°统一色标，白色表示物体外或无效GT，超过60°饱和显示。数值指标仍使用原始完整误差。</p>
<p><strong>reading：</strong>鲁棒方法在图像中央与下部的大片高误差区域明显改善；L1与Huber视觉接近。<strong>harvest：</strong>中央布面仍有大片高误差，三种模型都存在明显偏差，鲁棒损失只能部分缓解。harvest的P90从L2的59.77°变为L1的59.79°，说明平均改善并不保证最难区域或所有分位数都改善。这些图不能单独确定镜面反射、互反射和阴影各自的贡献。</p>''')
for o in ['readingPNG','harvestPNG']+[o for o in objects if o not in ['readingPNG','harvestPNG']]:
 opened=' open' if o in ['readingPNG','harvestPNG'] else ''
 parts.append(f'<details{opened}><summary>{o.removesuffix("PNG")}：法线与统一色标误差图</summary><img loading="lazy" src="results/analysis_real_v2/{o}_cropped.png" alt="{o}法线和误差对照"></details>')
parts.append('''<h2>6. 结果能支持什么结论？</h2><ol>
<li><strong>在当前8物体、已知光照、固定预处理协议下，鲁棒回归优于L2。</strong>L1全物体MAE改善且求解达标，是最扎实的主结论。它是这一基准上的实证结果，不是对所有材质、光照和场景的普遍保证。</li>
<li><strong>鲁棒性与纯高斯噪声效率存在权衡。</strong>先前受控合成实验中，σ=0.01且无异常时L2/Huber为0.481°，L1为0.601°；20%正向异常时L2为11.208°、L1为0.810°、固定η=0.1的Huber为2.185°。合成实验提供已知异常的机制对照；真实图像只能说明模型偏差下的实际收益。真实实验η=0.01，与合成固定η=0.1必须区分。</li>
<li><strong>优化问题求得足够精确，不代表物理模型足够准确。</strong>harvest的L1已经通过数值证书，仍有28.25° MAE，说明继续压低同一目标函数并不能保证准确法线。具体物理误差来源还需要额外诊断，当前不做因果断言。</li>
<li><strong>课程项目的价值是建模、求解核验与公平实验。</strong>可展示凸性、L1的LP形式、Huber等价稀疏误差形式、ADMM/交替求解与对偶证书。当前数据不支持“发明了新鲁棒损失”“显著超越L1的Huber方法”或“SOTA性能”等表述。</li></ol>
<h2>7. 哪个方法更适合本项目？</h2><p><strong>精度与可信度优先：选L1作为主鲁棒结果。</strong>其精度接近当前Huber，全部通过收敛检查，无需选择Huber阈值。<strong>速度优先：L2作为快速基线。</strong>当前实现耗时极低，但真实误差更大。<strong>Huber用于展示噪声与异常之间的折中：</strong>本轮没有表现出优于L1的实质精度收益，且需要补齐收敛核验。以上选择只针对本次实现和协议。</p>
<p>下一阶段维持基础方案：先补Huber未收敛子问题与验证集阈值检查，再按相同设备/精度/容差重复计时3次，最后补预先规定的少光照实验。不需要因此加入空间正则。当前主表足以形成课程报告的结果草稿，但Huber相关结论应保留上述限定。</p>
<h2>8. 可用于报告的结果表述</h2><p>在8个保留DiLiGenT物体的已知光照法线估计实验中，L1将等物体平均角误差从L2的17.65°降低至15.18°，相对改善14.0%，且所有测试物体的L1求解均满足逐像素对偶间隙容差。验证集选择的小阈值Huber得到相近误差，但部分像素仍未充分收敛，因此不能据细小均值差异区分两种鲁棒模型的精度优劣。复杂物体中残留的高角误差表明，鲁棒损失能够减轻模型偏差的影响，但不能消除简化光照反射模型的局限。</p>
<p class="note">数据为GPS-Net作者仓库固定提交的DiLiGenT副本，已做文件hash校验，未与官方zip逐字节对照；bear保留全部96光照。因部分文献的光照筛选与评测协议不同，本报告不直接与公开榜单数字比较。所有结果均来自本项目保存的运行文件，无测试集参数搜索、无挑选有利物体后汇总。</p>
</body></html>''')
(base/'REAL_RESULTS_REPORT.html').write_text(''.join(parts))
