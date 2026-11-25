# -*- coding: utf-8 -*-
from pathlib import Path
import json, html
p=Path(__file__).parent
r=json.loads((p/'synthetic_demo_20261009.json').read_text())
rows=''.join('<tr><td>'+html.escape(k)+'</td><td>'+f"{v['logdet']:.6f}"+'</td></tr>' for k,v in r['strategies'].items())
s='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>COMP9602 项目选题与执行方案</title><style>body{max-width:1050px;margin:40px auto;padding:0 25px;font:17px/1.75 system-ui;color:#203040}h1,h2{color:#12516b}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #c2cdd3;padding:10px;vertical-align:top}th{background:#edf4f6}code,pre{background:#edf2f4}pre{white-space:pre-wrap;padding:18px}a{color:#006a9d}</style>
<h1>COMP9602 课程项目：长期几何记忆与预算管理</h1><p>2026-10-09；根据本次核查与用户选定的研究线制定。本文是选题和执行方案，不是已完成研究论文，也不声称取得真实重建性能提升。</p>
<h2>1. 所有已找到的正式要求</h2><table><tr><th>要求</th><th>内容</th><th>出处</th></tr>
<tr><td>权重／组队</td><td>24%；每组1–2人。</td><td>开课课件第7页；大纲第2页</td></tr>
<tr><td>领域与文献</td><td>在自己的研究领域寻找想解决的优化问题，并调研该领域相关优化问题。</td><td>开课课件第7页；09-01 17:20</td></tr>
<tr><td>建模</td><td>建立优化模型，最好是凸问题；非凸可尝试课程技巧转凸或近似。</td><td>课件第7页；09-01 17:31–17:35</td></tr>
<tr><td>算法</td><td>设计／选择算法；课程算法或自行从论文学习的算法均可。</td><td>课件第7页；09-01 17:35</td></tr>
<tr><td>实现／实验</td><td>Python／Matlab实现测试；老师明确说小规模实验也可以。</td><td>课件第7页；09-01 17:54</td></tr>
<tr><td>报告</td><td>最终报告按短论文写，5页、双栏，含摘要、引言、正文、实验、参考文献等。</td><td>09-01 18:05–18:38</td></tr>
<tr><td>展示</td><td>不做现场presentation。</td><td>09-01 18:05</td></tr>
<tr><td>后续细则</td><td>老师说以后会公布更多细则。本次重新打开Project栏目仍为空。</td><td>09-01 19:26；2026-10-09 Moodle</td></tr></table>
<p><strong>仍未确认：</strong>截止日期、提交入口、报告文件格式／模板／字号、参考文献是否计入5页、是否交proposal、是否需选题审批、是否另交代码与数据、评分rubric、双人分工申报、项目迟交规则。当前没有发现必须提出全新算法或达到论文发表水平的明文要求，不能据此推定老师没有其他期待。</p>
<p>相关课程政策主要针对作业：自己理解并书写；抄袭双方该作业得0分；迟交每天扣15%，最多2天，之后不收。项目是否适用同一迟交政策待确认。AI相关口头说明强调理解自己的推理和最终自己写作，不等于直接提交生成内容的许可。</p>
<h2>2. 与你的研究方向的联系</h2><p>依据现有“跨访问持续重建”研究计划，你关注：物体几何与场景状态分离、跨访问关联与融合、来源和有效性、有限存储下保留哪些观测，以及重访时如何利用历史。Task 3.1已经提出在存储预算内最大化预期重访重建收益与变化证据覆盖。完整目标涉及集合选择、神经网络和动态关联，不能直接称为凸问题。本项目抽取其中可独立验证的<strong>几何观测选择</strong>子问题。</p>
<h2>3. 三个适合的选题</h2><table><tr><th>选题</th><th>优化核心</th><th>优点与边界</th></tr>
<tr><td><strong>A 首选：预算约束下的几何记忆选择</strong><br>Budget-Constrained Geometric Memory Selection via Convex Relaxation</td><td>基于固定观测信息矩阵的D-optimal选择；二元选择松弛为0–1连续变量。</td><td>联系未来对齐／几何估计、预算管理；凸性、梯度、KKT和取整都可展示。信息量是局部代理，不能声称等于真实重建质量。</td></tr>
<tr><td>B：兼顾覆盖与有效性的观测保留</td><td>固定观测—表面覆盖矩阵A，用t≤Az、0≤t≤1、cᵀz≤B最大化覆盖效用；加凹二次冗余惩罚可成凸QP。</td><td>更易解释、易扩展到大场景；可报告表面覆盖与过期记录比例。覆盖不能只靠未来真实可见性建立；先冻结历史估计的A。二元保留仍需松弛／取整。</td></tr>
<tr><td>C：长期记忆中的几何轨迹压缩</td><td>对已关联物体的位置序列，用观测误差＋二阶差分L1惩罚做凸趋势滤波。</td><td>适合状态版本／变化证据，算法与实验简单。惩罚参数并不直接保证严格字节预算；需要测量编码后存储和调节参数，且不能同时优化未知身份和旋转。</td></tr></table>
<p>建议以A为主，B作为成本较低的备选。不要在5页中同时加入身份关联、位姿估计、神经训练、动态场景预测和记忆选择；先把一个模块做完整。</p>
<h2>4. 首选题目的具体模型</h2><p><strong>问题：</strong>给定已观测的n条几何记录，只能保留k条，怎样保留互补的观测，使局部几何估计的不确定性尽量小？首版采用等成本记录；可变成本留作扩展。</p>
<pre>局部线性模型：yᵢ = Hᵢx + εᵢ，协方差 Rᵢ ≻ 0
固定信息贡献：Jᵢ = Hᵢᵀ Rᵢ⁻¹ Hᵢ ⪰ 0；先验 J₀ ≻ 0
原离散问题：maximize log det(J₀ + Σᵢ zᵢJᵢ)
             subject to Σᵢ zᵢ = k，zᵢ ∈ {0,1}
连续松弛：  maximize log det(J₀ + Σᵢ zᵢJᵢ)
             subject to Σᵢ zᵢ = k，0 ≤ zᵢ ≤ 1
等价凸最小化：minimize −log det(J₀ + Σᵢ zᵢJᵢ)
梯度：∂f/∂zᵢ = tr(M(z)⁻¹Jᵢ)，其中 f=log det M
变成本扩展：用 Σᵢ cᵢzᵢ ≤ B 替代等成本约束。</pre>
<p><strong>为什么凸：</strong>信息矩阵是变量的仿射函数，负log-det在正定锥上凸，约束是线性的。J₀保证正定。这个论证只适用于固定的Hᵢ、Rᵢ、对应关系和线性化点；若同时优化相机位姿、神经特征或动态对应，整体凸性不再成立。</p>
<p><strong>理论假设：</strong>相加的信息量采用独立观测误差假设。相邻视频帧与同一网络输出可能相关，须限制冗余／采样间距并做敏感性实验，不能把所有相关观测当作独立信息而不说明。几何矩阵可在已知相机与固定点对应下，由投影对3D地标的Jacobian构造；这是线性化模型，不是原始透视重建的全局凸优化。</p>
<h2>5. 算法与可交付内容</h2><ol><li>自己实现投影梯度上升＋回溯线搜索，求连续松弛。</li><li>等成本下，投影到0≤z≤1且Σz=k；选择最大k个权重，之后进行单交换局部改进。</li><li>用一阶凹性上界给连续最优值证书，并与取整结果比较。小规模用穷举验证离散最优。</li><li>后续可用CVXPY求解器对照自写算法；当前环境没有CVXPY，未安装也未声称已做该对照。</li></ol>
<p>变成本不能直接top-k。需要预算可行的取整方案并逐次检查成本；投影算法也要相应修改。连续松弛的全局最优不等于离散选择的全局最优。</p>
<h2>6. 实验设计</h2><p><strong>第一阶段：可控合成实验。</strong>重复视角、互补视角、不同噪声、不同预算；比较随机、FIFO、单条信息量top-k、greedy D-opt、凸松弛取整，以及小规模穷举。报告log-det、状态估计RMSE、耗时、预算、取整损失与松弛上界间隙。所有随机实验固定种子并重复多次。</p>
<p><strong>第二阶段：真实序列最小验证。</strong>从现有数据中选3个具有标定位姿／深度真值的小序列，每段约50–100帧。先将观测划分为历史候选和之后的重访测试；从历史中抽取固定几何记录，比较保留10%、20%、40%预算时的几何误差和覆盖。记录实际占用字节与选择开销。已有数据是否适用、标定／真值是否完整，还没有在本轮逐项核验。</p>
<p><strong>公平性：</strong>所有策略采用同一组候选、同一几何来源、同一预算、同一重建后端；在线选择不得读未来帧或测试真值。测试真值只用于评估，超参数在独立验证序列确定。离线全序列oracle只能单独标注。若只做子集选择＋几何融合，不能声称改进了某个神经网络的内部memory机制；若不接渲染后端，不能报告或暗示NVS提升。</p>
<p><strong>失败也有价值：</strong>若greedy和凸松弛相同，比较求解开销、证书与稳定性；若代理信息量提高而真实误差不降，要分析线性化、相关噪声、遮挡和对应误差。不能只保留有利场景。</p>
<h2>7. 本次已完成的启动实验</h2><p>独立的NumPy脚本 <a href="memory_selection_demo.py">memory_selection_demo.py</a> 已运行：14条合成记录、6维状态、保留4条。完成梯度有限差分校验、预算可行性检查、连续上界检查，并穷举1001个离散子集。</p><table><tr><th>策略</th><th>log-det（越大越好；仅合成数据）</th></tr>'''+rows+'''</table>
<p>本次凸松弛取整与greedy均找到该合成例子的离散最优，不能据此声称凸松弛优于greedy。梯度最大绝对误差约9.95×10⁻¹⁰，预算恰为4；连续最优上界与离散最优之间约0.172828。完整数据见<a href="synthetic_demo_20261009.json">JSON结果</a>。本实验只验证实现与模型可运行，没有使用真实图片、深度或重建网络。</p>
<h2>8. 工作安排与5页报告结构</h2><p>工作顺序建议：先扩展合成实验与算法对照→核验现有数据和几何记录接口→做3个小序列的预算曲线→补充相关性／失配消融→写报告。先按2–3周的小项目工作量安排，这不是老师公布的截止日期。5页可分为引言与相关工作、问题及凸性、算法与界、实验、结论和参考文献；参考文献是否计入5页仍待正式通知。</p>
<h2>9. 初始阅读与出处</h2><ul>
<li><a href="https://moodle.hku.hk/mod/resource/view.php?id=4226720">课程大纲</a>；<a href="https://moodle.hku.hk/mod/resource/view.php?id=4250894">开课课件第7页</a>；<a href="https://moodle.hku.hk/course/section.php?id=1605026">Project栏目</a>。</li>
<li><a href="https://web.stanford.edu/~boyd/papers/sensor_selection.html">Joshi &amp; Boyd, Sensor Selection via Convex Optimization, 2009</a>：最接近本项目的优化基础。传感器子集的凸松弛、取整与性能界是已有方法，不能包装成新算法；贡献应定位为几何记忆问题的建模、实现与评估。</li>
<li><a href="https://web.stanford.edu/~boyd/cvxbook/">Boyd &amp; Vandenberghe, Convex Optimization</a>：凸性、最优实验设计、对偶及数值算法。</li>
<li><a href="https://arxiv.org/abs/2408.16061">Spann3R: 3D Reconstruction with Spatial Memory</a>；<a href="https://arxiv.org/abs/2501.12387">CUT3R: Continuous 3D Perception Model with Persistent State</a>：用于理解重建记忆场景，不声称这两篇采用本项目的log-det选择。</li>
</ul></html>'''
out=p/'COMP9602_项目要求与选题方案.html'
if out.exists():raise FileExistsError(out)
out.write_text(s,encoding='utf-8')
from html.parser import HTMLParser
HTMLParser().feed(s)
print(out.resolve())
