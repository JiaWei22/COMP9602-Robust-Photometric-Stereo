# -*- coding: utf-8 -*-
import csv,json,html
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'results/extension_final_v4'
a=json.loads((root/'analysis/summary.json').read_text())
main=list(csv.DictReader((root/'main/metrics.csv').open()))
objects=sorted(set(r['case'] for r in main if r['split']=='test'))
methods=['l2','l1','huber']; by={(r['case'],r['method']):r for r in main if r['split']=='test'}
old=json.loads((base/'results/real_v2/summary.json').read_text())
verify=json.loads((root/'verification_v3_real_huber.json').read_text())
maxerr=max(r['max_reference_relative_objective_error'] for r in verify['results'])
A=a['main']; eta=a['frozen_eta']['eta']; T=a['timing_macro_mean_of_object_medians']; F={(r['lights'],r['method']):r for r in a['few_lights']}
parts=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>COMP9602 完整补充实验结果</title><style>body{max-width:1120px;margin:36px auto;padding:0 24px;font:17px/1.8 system-ui;color:#243440}h1,h2{color:#175569;line-height:1.4}h2{margin-top:2em}table{border-collapse:collapse;width:100%;margin:20px 0;font-size:15px}td,th{border:1px solid #cbd5dc;padding:9px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e9f3f6}.lead{padding:20px;background:#edf7f2;border-left:5px solid #398863}.note{color:#586a75}img{width:100%;height:auto}a{color:#096d93}details{margin:18px 0;border:1px solid #d7e1e7;padding:12px}summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;background:#eff3f6;padding:18px}.scroll{overflow-x:auto}</style></head><body>
<h1>Huber收敛修正、重复计时与少光照实验</h1><p class="lead"><strong>本轮补充实验全部完成。</strong>38次主实验（14次验证+24次测试）、72次重复计时、360次少光照实验，共470次求解，全部满足逐像素归一化对偶间隙≤10⁻⁴。数据为DiLiGenT固定版本副本，验证集为ball/pot1，其余8物体测试。原先178个未收敛像素另外通过10⁻⁸容差和独立参考求解核验。旧实验保留，新结果汇总于extension_final_v4。</p>
<p><a href="REAL_RESULTS_REPORT_v2.html">上一版结果归档</a> · <a href="results/extension_final_v4/analysis/summary.json">补充实验汇总JSON</a> · <a href="results/extension_final_v4/main/metrics.csv">新版主表CSV</a> · <a href="results/extension_final_v4/timing/metrics.csv">72次计时CSV</a> · <a href="results/extension_final_v4/few_lights/metrics.csv">360次少光照CSV</a></p>
<h2>1. 修复了什么：保持模型不变，改进求解</h2><p>原始Huber交替最小化在小阈值下收敛慢。新版采用QR预条件加速梯度，按像素在梯度与动量不相容时重启。QR只是变量变换，不增加正则项：L=QR，QᵀQ=I，X=RG；目标为Σhη(Y−QX)，梯度是−Qᵀclip(Y−QX,−η,η)，Lipschitz常数≤1，故单位步长可用。求解后用三角方程恢复G。96光照主表和重复计时的L2、L1算法保持不变。少光照阶段的L1另外采用等价LP补齐未达标像素，详见下文；仍无空间正则。</p>''']
parts.append(f'<p>最初无重启的加速版本在10⁻⁸核验中仍有振荡，因此未作为最终实现。加入重启后，原先验证集6个、测试集172个未收敛像素全部通过；与独立BFGS目标值的最大相对差为{maxerr:.3g}。正式实验保持原有10⁻⁴容差，未通过放松容差获得“收敛”。这些证书约束优化目标精度，不直接给出角度误差上界。</p>')
parts.append('<table><tr><th>阶段</th><th>求解数</th><th>最大归一化gap</th><th>最多迭代轮数</th></tr>')
for name,label in [('main','验证与主表'),('timing','重复计时'),('few_lights','少光照')]:
 c=a['certificates'][name];parts.append(f'<tr><td>{label}</td><td>{c["cases"]}</td><td>{c["max_gap"]:.6g}</td><td>{c["max_iterations"]}</td></tr>')
parts.append('</table><h2>2. 重新确认Huber阈值</h2><p>仍只使用ball和pot1验证，候选集合仍为{0.01,0.03,0.1,0.3,1.0}；十次Huber候选求解全部收敛之后，根据两物体等权平均MAE选取一个全局阈值，测试集不调参。</p><table><tr><th>η</th><th>ball MAE</th><th>pot1 MAE</th><th>验证宏平均MAE</th></tr>')
for e,score in a['frozen_eta']['validation_mae'].items():
 vals=[]
 for obj in ['ballPNG','pot1PNG']:
  r=next(r for r in main if r['split']=='validation' and r['method']=='huber' and r['case'].startswith(obj) and float(r['eta'])==float(e));vals.append(float(r['mae']))
 parts.append(f'<tr><td>{e}</td><td>{vals[0]:.5f}°</td><td>{vals[1]:.5f}°</td><td>{score:.5f}°</td></tr>')
parts.append(f'</table><p><strong>重新选择的阈值为η={eta}，与上一版相同。</strong>这是原候选范围内的最优选择；最优点位于边界，不能宣称已找到所有正阈值中的全局最佳值。本轮没有继续扩展阈值搜索范围，以保留原验证协议。</p><img src="results/extension_final_v4/analysis/validation_eta_v3.png" alt="全部收敛后的阈值验证曲线">')
parts.append('<h2>3. 新版96光照主表</h2><p>8个保留测试物体等权平均。pot2的73个无效GT像素仍统一排除，304,391个有效测试像素；输入和预处理不变。全部方法通过数值证书。</p><table><tr><th>方法</th><th>宏平均MAE</th><th>相对L2降低</th><th>原v2 MAE</th><th>预测失败率</th></tr>')
for m in methods:
 parts.append(f'<tr><td>{m.upper()}</td><td>{A[m]["mae"]:.5f}°</td><td>{100*(1-A[m]["mae"]/A["l2"]["mae"]):.2f}%</td><td>{old[m]["macro_mae"]:.5f}°</td><td>{100*A[m]["failure_rate"]:.3f}%</td></tr>')
parts.append('</table><table><tr><th>物体</th><th>L2 MAE</th><th>L1 MAE</th><th>Huber MAE</th></tr>')
for o in objects:
 parts.append('<tr><td>'+o.removesuffix('PNG')+'</td>'+''.join(f'<td>{float(by[o,m]["mae"]):.3f}°</td>' for m in methods)+'</tr>')
parts.append('</table>')
parts.append(f'<p>L1与Huber宏平均MAE相差{abs(A["l1"]["mae"]-A["huber"]["mae"]):.5f}°。收敛修正消除了上一版的未达标标记，但不能据如此微小差异宣称某方法具有统计显著精度优势。小阈值Huber接近L1的损失行为，结果相近与此一致。</p>')
parts.append('<h2>4. 3次重复计时：比较当前实现</h2><p>单张V100S GPU0，float64、相同chunk与停止容差。每物体对三种算法预热，再循环调整方法顺序，记录3次。下面先对每物体取中位时间，再对8物体等权平均；不是把不同物体当成同一任务的重复测量。</p><table><tr><th>方法</th><th>跨物体平均的中位求解时间</th></tr>')
for m in methods:parts.append(f'<tr><td>{m.upper()}</td><td>{T[m]:.5f} 秒</td></tr>')
parts.append('</table><table><tr><th>物体</th><th>L2 中位[min,max] 秒</th><th>L1 中位[min,max] 秒</th><th>Huber 中位[min,max] 秒</th></tr>')
for o in objects:
 parts.append('<tr><td>'+o.removesuffix('PNG')+'</td>')
 for m in methods:
  t=next(t for t in a['timing_per_object'] if t['object']==o and t['method']==m)
  parts.append(f'<td>{t["median"]:.4f} [{t["min"]:.4f}, {t["max"]:.4f}]</td>')
 parts.append('</tr>')
parts.append('</table><p class="note">新版计时包括完整求解调用：光照矩阵准备、QR/伪逆、GPU传输、迭代和证书；不含图片加载、逐像素尺度计算、评测与写盘。旧版计时不包含光照预计算，不能直接用v2/v3时间比作为严格加速倍数。三次重复足以提供初步稳定性检查，仍不足以代表所有硬件和系统负载。计时属于“损失+具体求解器”的实现比较，不是损失函数本身的固有复杂度排序。</p>')
if T['huber'] < T['l1']:
 parts.append(f'<p><strong>本次实现中，Huber的跨物体中位时间均值比L1快约{T["l1"]/T["huber"]:.2f}倍。</strong>因此应更新旧版推荐：若考虑速度与当前近似持平的精度，新版Huber更有实用优势；L1仍是无需阈值的简洁鲁棒基线。这个倍数是同一新版计时边界下的对比。</p>')
else:
 parts.append('<p>按当前重复计时，L1仍更快；它也是无需阈值的简洁鲁棒基线。Huber提供平滑与鲁棒的折中，但本次实现未展现速度优势。</p>')
parts.append(f'<p>少光照初次试跑中，12光照bear有3个L1像素在30,000轮ADMM后仍未通过证书。原试跑已保留。正式少光照阶段改为先做最多3,000轮ADMM，仅对未达标像素使用同一L1目标的HiGHS线性规划求解，并重新验证原始—对偶间隙。共处理{a["certificates"]["few_lights"]["lp_polished_pixel_solves"]:,}个像素求解实例（跨子集重复计数，不是唯一物理像素数）。固定阈值、光照索引和评测不变；本轮96光照速度表仍来自原ADMM实现，不能当作混合LP实现的计时。</p>')
parts.append('<h2>5. 少光照：全部8物体、5个固定种子</h2><p>每个种子产生一个96光照排列，取前12/24/48个，子集嵌套；各方法和各物体共享同一索引。每种子先平均8物体MAE，再计算5种子的均值±样本标准差。96光照为新版确定性主表，没有伪造随机误差条。Huber保持已冻结阈值，尺度仅由当前可用光照的观测计算。</p><table><tr><th>光照数</th><th>L2 MAE</th><th>L1 MAE</th><th>Huber MAE</th></tr>')
for n in [12,24,48,96]:
 parts.append(f'<tr><td>{n}</td>')
 for m in methods:
  v=F[n,m];sd=v['std_across_seeds'];formatted=f'{v["macro_mae"]:.3f}°' if sd is None else f'{v["macro_mae"]:.3f} ± {sd:.3f}°'
  parts.append('<td>'+formatted+'</td>')
 parts.append('</tr>')
parts.append('</table><img src="results/extension_final_v4/analysis/lights_and_timing_v2.png" alt="少光照宏平均误差及重复计时"><img src="results/extension_final_v4/analysis/lights_per_object.png" alt="各物体少光照误差曲线">')
parts.append('<p><strong>实际数量效应：</strong>')
for m in methods:
 parts.append(f'{m.upper()}在12光照时为{F[12,m]["macro_mae"]:.3f}°，96光照时为{F[96,m]["macro_mae"]:.3f}°；48相对96的差为{F[48,m]["macro_mae"]-F[96,m]["macro_mae"]:+.3f}°。')
parts.append('</p><p>按“物体×光照数×种子”逐案例比较：')
for m in ['l1','huber']:
 q=a['few_pairwise'][m]
 parts.append(f'{m.upper()}在{q["better_than_l2_cases"]}/{q["total_cases"]}个案例的MAE低于L2。')
parts.append('这也提醒我们，宏平均优势不等于每个子集上必然获胜。</p>')
parts.append('<p>减少光照的影响必须按上表和各物体曲线判断，不能预设每个物体都单调变化。不同子集改变光照覆盖、条件数和异常观测比例；图中的随机误差条是光照抽样波动，不是算法随机初始化的不确定性。五种子不是五个独立数据集，不能据此推广至全部场景。光照矩阵满秩也不保证L1解唯一；因此凸优化证书只能确认目标值足够接近最优，不能证明法线真实或唯一。</p>')
parts.append('<h2>6. 本轮能支持的结论</h2><ol><li>保持凸目标不变，改进求解算法可以消除原先的Huber数值收敛问题；独立参考核验与全实验对偶证书共同支持这一点。</li><li>原验证阈值在充分收敛后得到确认；没有通过测试集参数搜索提高分数。</li><li>鲁棒损失在96光照基准上的总体优势仍然成立，但L1/Huber差距很小，不能称为精度上的实质胜负。复杂物体残留高误差，反映简化模型的局限。</li><li>速度结论要随求解器改变而更新。新版三次计时提供比旧单次记录更可靠的实现层面对比；不能将旧版“Huber更慢”写成理论结论。</li><li>少光照实验同时展示精度、光照数量和子集随机性的关系；应逐物体呈现，不能只挑选有利案例。</li></ol>')
parts.append('<h2>7. 新版法线与误差图</h2><p>按原mask边界裁剪展示，完整分辨率评测不变。误差图统一0–60°；高于60°仅显示饱和色，统计仍用原值。</p>')
for o in ['readingPNG','harvestPNG']+[o for o in objects if o not in ['readingPNG','harvestPNG']]:
 parts.append(f'<details{" open" if o in ["readingPNG","harvestPNG"] else ""}><summary>{o.removesuffix("PNG")}</summary><img loading="lazy" src="results/extension_final_v4/main_analysis/{o}_cropped.png" alt="{o}法线和误差图"></details>')
parts.append('<h2>8. 可复现证据</h2><pre>远程根目录：/data/comp9602_ps_20261017\n代码：release_v3/（主表/计时）；release_v4/（少光照LP补齐）\n本轮结果：runs/extension_final_v4/\n启动前协议：frozen_protocol.json\n各阶段：main/、timing/、few_lights/\n完成标记：COMPLETE.json\n进度记录：controller_v4_status.json\n独立核验：verification_v3_restart.json、verification_v3_real_huber.json、verification_v4_lp.json\n所有原始v2结果及未采用的无重启加速版本均保留。</pre><p class="note">数据来源、bear保留96光照、pot2公共GT掩码与原报告一致。本轮没有重新运行此前已完成的180组合成实验；这些旧结果使用原求解实现及固定η=0.1，不能替代新版真实数据计时。本项目不宣称新损失函数或公开榜单最优性能。</p></body></html>')
# Close aggregate tables before opening the next table.
text=''.join(parts)
(base/'REAL_RESULTS_REPORT_v3.html').write_text(text)
print('Wrote report',base/'REAL_RESULTS_REPORT_v3.html')
