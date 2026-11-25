# COMP9602 — Robust Calibrated Photometric Stereo

**已知多光照下的鲁棒表面法线恢复：L2、L1 与 Huber 凸回归的数学推导、数值验证和实验比较。**

本项目是香港大学 COMP9602 Optimization 课程项目。输入同一物体在不同已知光照下的图像，逐像素估计表面法线，研究鲁棒损失如何缓解阴影、高光等对 Lambertian 线性模型的偏离。项目不使用神经网络，不估计未知光照，也不加入空间正则。

[阅读五页英文论文](project/photometric_stereo/paper_20261017/output/pdf/COMP9602_Robust_Photometric_Stereo.pdf) · [完整数据与结果下载](https://github.com/JiaWei22/COMP9602-Robust-Photometric-Stereo/releases/tag/complete-project-2026-11-25) · [实验代码](project/photometric_stereo/release_v5_20261020/) · [复现步骤](#reproduction)

## 1. 项目内容与方法

项目包含凸性与解存在性证明、稀疏误差与 Huber 的等价关系、对偶及 KKT 条件、求解器实现、原始—对偶间隙停止条件，以及独立参考求解器的验证。

给定光照矩阵 $L\in\mathbb{R}^{m\times3}$ 和强度校正后的像素观测 $b$，先计算固定尺度 $s=\max(\operatorname{median}_i|b_i|,10^{-6})$，令 $y=b/s$。优化变量为缩放法线 $g$；非零解通过 $\hat n=g/\|g\|_2$ 恢复单位法线。令 $r=y-Lg$：

| 方法 | 优化目标 | 当前实现 |
| :--- | :--- | :--- |
| L2 | $\frac12\|r\|_2^2$ | SVD 伪逆，直接最小二乘 |
| L1 | $\|r\|_1$ | ADMM；部分单独标明的实验对未达容差像素使用 HiGHS LP 补全 |
| Huber | $\sum_i h_\eta(r_i)$ | QR 坐标变换、单位步长加速梯度和逐像素自适应重启 |

Huber 在 $|t|\le\eta$ 时取 $h_\eta(t)=t^2/2$，否则取 $\eta|t|-\eta^2/2$。残差是仿射函数，三个损失均为凸函数，因此这些估计问题是凸优化问题。法线归一化是求解后的处理，不向优化变量施加非凸单位球约束。

**研究定位：**比较已有的凸估计器和这些具体实现；不宣称提出新损失、新算法、真实异常支撑恢复保证或全面优于已有光度立体方法。

## 2. 主要实验结果

### DiLiGenT：96 光照主实验

使用十个物体：Ball、Pot1 用于阈值验证，其余八个用于测试。这是本项目划分，不是数据集官方训练／测试划分。每个物体先计算有效像素的平均角误差（MAE），再对八个物体等权平均，**数值越小越好**。

| 测试物体 | L2 MAE (°) | L1 MAE (°) | Huber MAE (°) |
| :--- | ---: | ---: | ---: |
| Bear | 8.94 | 7.22 | 7.22 |
| Buddha | 15.13 | 12.42 | 12.42 |
| Cat | 8.45 | 7.16 | 7.16 |
| Cow | 25.61 | 23.79 | 23.78 |
| Goblet | 18.66 | 16.15 | 16.15 |
| Harvest | 30.55 | 28.25 | 28.25 |
| Pot2 | 14.79 | 13.26 | 13.25 |
| Reading | 19.12 | 13.17 | 13.17 |
| **八物体 Macro MAE (°)** | **17.654** | **15.176** | **15.177** |
| **平均求解时间 (s)** | **0.0112** | **9.0916** | **1.1544** |

来源：[论文结果表](project/photometric_stereo/paper_20261017/tables/main_results.tex)和 Release 中 `photometric_stereo/results/revision_v5_20261020/timing/metrics.csv`。表内物体数值按论文舍入。

- L1 和 Huber 在这八个物体上均优于 L2，宏平均误差降低约 **14.0%**。
- L1 与 Huber 的宏平均差仅约 **0.0011°**，不能据此建立有意义的精度排名。
- Huber 比此处的 L1 ADMM 实现快约 **7.88 倍**；L2 仍然最快。这是实现与协议相关的结果，不是损失函数固有的速度保证。
- Cow、Harvest 仍有较大误差，说明优化收敛不能消除反射、遮挡和线性成像模型的失配。

**计时口径：**Huawei Cloud Tesla V100S 32 GB，PyTorch 2.4.0 / CUDA 12.1，float64，8,192 像素分块。逐物体预热后各方法重复三次，循环改变执行顺序，并同步 GPU；先取每个物体的时间中位数，再跨物体平均。包括矩阵准备、传输、迭代和证书检查；不包括图像加载、归一化、评测与保存。

### 少光照、阈值与可控污染

| 实验 | 主要观察 | 解释边界 |
| :--- | :--- | :--- |
| 12 光照，五个子集种子 | L2 **18.301 ± 0.306°**；L1 **16.830 ± 0.414°**；Huber **16.795 ± 0.406°** | ± 是五个种子级宏平均的样本标准差，不是总体置信区间 |
| 12 / 24 / 48 光照 | 两个鲁棒方法分别在 120 个物体—种子—数量组合中的 **119 个**优于 L2 | 少光照不能完全由鲁棒拟合补偿；每个子集重新计算归一化尺度 |
| 扩展阈值验证 | η=0.001 与 0.003 约 **5.2284°**，η=0.01 约 **5.2358°** | 验证曲线近乎平坦；主对比仍固定原先选定的 η=0.01，η=0.001 是独立敏感性分支 |
| 数值精度检查 | 合成实验 **360** 次独立参考检查全部通过，最大缩放目标差 **1.93×10⁻⁶** | 检查的是目标值精度，不保证法线唯一或几何正确 |

以下合成结果固定高斯噪声 σ=0.03，报告五个种子各 1,024 像素 MAE 的均值：

| 污染设置 | L2 | L1 | Huber η=0.01 | Huber η=0.1 |
| :--- | ---: | ---: | ---: | ---: |
| 无粗大污染 | 1.44° | 1.81° | 1.71° | 1.44° |
| 30% 正向加性污染 | 12.25° | 3.24° | 3.16° | 4.18° |
| 30% 对称加性污染 | 17.07° | 2.66° | 2.57° | 3.26° |

较大的 Huber 阈值在纯高斯噪声下接近 L2；较小阈值在这里的粗大污染下更鲁棒。完整实验同时包含 σ=0.01、0.03，共 **280 次求解**。对称污染允许负观测且不裁剪，是回归压力测试，不是物理阴影模拟，也不用于速度比较。

### 不同实验协议不能混用

| 协议 | 停止条件 / 预算 | L1 LP 补全 |
| :--- | :--- | :--- |
| 96 光照主实验（v5） | 容差 10⁻⁴；L1 与 Huber 最多 30,000 次；Huber 用缩放间隙 | 无 |
| 早期少光照（v4） | 容差 10⁻⁴；Huber 用旧间隙；L1 ADMM 最多 3,000 次 | 80,884 个像素—求解实例；包括不同子集的重复像素 |
| 可控污染（v6 LP 完成版） | 容差 10⁻⁵；最多 30,000 次；Huber 用缩放间隙 | 52 个像素—求解实例 |

L1 的间隙为 $(P-D)/(1+|P|+|D|)$；主实验 Huber 为 $(P-D)/(\eta+|P|+|D|)$。所有像素通过后才接受该次迭代求解。它们是浮点数值诊断，容差不直接给出角误差界。未完成的历史运行也保留在归档中，不能当作最终结果。

## 3. 可视化

### 法线恢复与角误差图

![96 光照下 Bear、Cow、Harvest 的法线与误差对比](project/photometric_stereo/paper_20261017/figures/revision_v6_20261020/qualitative_compact.png)

对应论文 Figure 1。颜色按 $(n+1)/2$ 编码法线；误差图共享 0–60° 显示尺度，标注 MAE 未作裁剪。白色区域在物体外或真值无效。Bear 展示改善，Cow 和 Harvest 展示残余困难；这是有意选取的对照案例，不是随机抽样。

### 光照数量、验证阈值和污染敏感性

![光照数量、阈值及两类合成污染的敏感性](project/photometric_stereo/paper_20261017/figures/revision_v6_20261020/comparison_v6.png)

对应论文 Figure 2：依次是少光照、扩展验证、正向污染和对称污染。合成面板为 σ=0.03，误差条为五个种子的样本标准差；两种 Huber 阈值预先固定。

## 4. 论文、代码与归档入口

| 内容 | 入口 |
| :--- | :--- |
| 最终五页双栏英文论文 | [PDF](project/photometric_stereo/paper_20261017/output/pdf/COMP9602_Robust_Photometric_Stereo.pdf) · [LaTeX](project/photometric_stereo/paper_20261017/main.tex) · [参考文献](project/photometric_stereo/paper_20261017/references.bib) |
| 数学推导与代码核对 | [theory_audit_20261017](project/photometric_stereo/theory_audit_20261017/) |
| 主实验、扩展验证、重复计时 | [release_v5_20261020](project/photometric_stereo/release_v5_20261020/) |
| 少光照求解器与历史控制脚本 | [release_v4](project/photometric_stereo/release_v4/) |
| 可控污染与独立参考检查 | [release_v6_20261020](project/photometric_stereo/release_v6_20261020/) · [LP 补全说明](project/photometric_stereo/release_v6_20261020/README_LP.md) |
| 迭代实验报告 | [v6 报告](project/photometric_stereo/ITERATION_V6_REPORT_20261020.html) · [主实验修订报告](project/photometric_stereo/REVISION_RESULTS_REPORT_20261020.html) |
| 项目计划 | [计划目录](project/photometric_stereo_plan/) |
| 完整数据、原始结果及历史版本 | [GitHub Release](https://github.com/JiaWei22/COMP9602-Robust-Photometric-Stereo/releases/tag/complete-project-2026-11-25) |

Git 中的 `project/` 便于浏览代码、文档、图表和 PDF；**数据和完整结果在 Release，不会随普通 `git clone` 下载**。HTML 报告需下载后用浏览器打开，GitHub 文件页主要展示源代码。

Release 中两个归档合计保存 **3,390 个项目文件、1,476,732,772 字节原始内容**：

- `COMP9602-complete-project.tar.gz`：主归档，数据、代码、结果、历史论文版本等。
- `COMP9602-recovered-results.tar.gz`：补充两份从原 Huawei Cloud 运行恢复的历史 NPZ；服务器 SHA-256 已核对。完整恢复必须解压两者。
- `COMPLETE_FILE_MANIFEST.json`：逐文件路径、大小、SHA-256 和所属归档；仓库 [FILE_MANIFEST.json](FILE_MANIFEST.json) 为同一快照清单。
- `SHA256SUMS.txt`：两个压缩包的校验值；[RECOVERY_MANIFEST.json](RECOVERY_MANIFEST.json) 记录恢复来源。

清单描述 **2026-11-25 的项目归档快照**，不描述后来更新的根 README。可重建的 Python 虚拟环境、缓存、OS 元数据、内嵌 Tectonic 可执行文件不在归档中，详见 [EXCLUDED_RUNTIME_FILES.json](EXCLUDED_RUNTIME_FILES.json)。原项目文件没有被删除或覆盖。

<a id="reproduction"></a>
## 5. 完整复现步骤

以下命令使用 Bash。完整 GPU 实验建议在 Linux / NVIDIA CUDA 主机（包括 Huawei Cloud）运行。CPU 可用于小规模自检，但不复现论文的 GPU 时间；其他显卡或软件环境也不能保证逐位一致或相同运行时间。

### 5.1 获取代码、数据和已发表结果

仓库当前为私有，需要具有访问权限的 GitHub 账户，并已安装、登录 GitHub CLI（`gh auth login`）。

```bash
gh repo clone JiaWei22/COMP9602-Robust-Photometric-Stereo
cd COMP9602-Robust-Photometric-Stereo
export REPO_ROOT="$PWD"
export REPRO_ROOT="$(mktemp -d "$REPO_ROOT/reproduce.XXXXXX")"
mkdir "$REPRO_ROOT/downloads"
gh release download complete-project-2026-11-25 \
  --repo JiaWei22/COMP9602-Robust-Photometric-Stereo \
  --dir "$REPRO_ROOT/downloads" \
  --pattern 'COMP9602-*.tar.gz' \
  --pattern 'SHA256SUMS.txt' \
  --pattern 'COMPLETE_FILE_MANIFEST.json'
cd "$REPRO_ROOT/downloads"
# Linux；macOS 可改为 shasum -a 256 -c SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
tar -xzf COMP9602-complete-project.tar.gz -C "$REPRO_ROOT"
tar -xzf COMP9602-recovered-results.tar.gz -C "$REPRO_ROOT"
export PS_ROOT="$REPRO_ROOT/comp9602_project/photometric_stereo"
export DATA_ROOT="$PS_ROOT/data/gpsnet_mirror/pmsData"
export RUN_ROOT="$REPRO_ROOT/new_runs"
mkdir "$RUN_ROOT"
```

`PS_ROOT` 是新解压的工作副本，`RUN_ROOT` 只保存新实验。每次完整复现使用新的目录；下文脚本通常拒绝已存在的输出目录。不要将旧 `results/` 用作新输出，也不要把新生成文件加入原快照校验清单。

验证解压文件（可选但推荐；会读取全部约 1.48 GB 内容）：

```bash
python3 - <<'PY'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ['REPRO_ROOT'])
rows = json.loads((root/'downloads/COMPLETE_FILE_MANIFEST.json').read_text())
for row in rows:
    p = root/'comp9602_project'/row['path']
    assert p.stat().st_size == row['bytes'], p
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    assert h.hexdigest() == row['sha256'], p
print('Verified files:', len(rows))
PY
```

### 5.2 创建环境并检查数据

记录的主要环境为 Python **3.10.12**、NumPy **1.26.4**、PyTorch **2.4.0+cu121**、Tesla V100S-PCIE-32GB。下面固定核心数值环境，其余依赖不是完整的原始 lockfile；各归档运行的 `environment.json` 和源码哈希是追溯依据。

```bash
python3.10 -m venv "$REPRO_ROOT/venv"
source "$REPRO_ROOT/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install 'numpy==1.26.4' scipy matplotlib 'opencv-python-headless<4.12'
# Linux + NVIDIA，已有兼容驱动：
python -m pip install 'torch==2.4.0' --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

仅做 CPU 自检时，用适合本机的 PyTorch 安装替代 CUDA 命令，并将可配置的 `--device` 改为 `cpu`。下文配对计时和少光照代码固定使用 `cuda:0`。

数据根目录应包含 `ballPNG`、`pot1PNG` 和八个测试物体目录；每个目录有 96 张 uint16 图像，以及 `filenames.txt`、`mask.png`、`light_directions.txt`、`light_intensities.txt`、`Normal_gt.mat`。Release 已附数据，无需另行下载；如替换数据源，应核对原始文件和输入哈希，不能仅凭物体名称认为协议相同。

```bash
cd "$PS_ROOT/release_v5_20261020"
python - <<'PY'
import os
from pathlib import Path
from experiment import load_object
root = Path(os.environ['DATA_ROOT'])
objects = ['ballPNG','pot1PNG','bearPNG','buddhaPNG','catPNG',
           'cowPNG','gobletPNG','harvestPNG','pot2PNG','readingPNG']
for name in objects:
    L, Y, gt, mask, hashes = load_object(root/name)
    print(name, 'lighting', L.shape, 'observations', Y.shape)
PY
```

加载器检查图像类型、光照维度与强度，按 uint16/65535、RGB 通道光强校正、RGB 平均的顺序预处理；随后求解器调用前做观测中位数尺度归一化。真值只用于评测／验证选阈值，不参与测试预处理。评测排除 73 个 Pot2 无效真值像素；近零或非有限预测记为 180°。

### 5.3 先做小规模数值检查

```bash
cd "$PS_ROOT/release_v5_20261020"
python verify_revision.py --device cpu --out "$RUN_ROOT/solver_checks_cpu.json"
cd "$PS_ROOT/release_v6_20261020"
python run_controlled_lp.py --device cpu --smoke --out "$RUN_ROOT/smoke"
```

Smoke 仅 12 次小规模求解，用于检查环境和执行流程，**不能纳入论文结果**。正式 GPU 检查可使用 `verify_revision.py --device cuda:0` 并指定新的输出文件。

### 5.4 重跑 96 光照、验证阈值和重复计时

```bash
cd "$PS_ROOT/release_v5_20261020"
python verify_revision.py --device cuda:0 --out "$RUN_ROOT/solver_checks_gpu.json"
python -u run_revision.py --data "$DATA_ROOT" \
  --device cuda:0 --out "$RUN_ROOT/primary_v5"
python verify_provenance.py --new "$RUN_ROOT/primary_v5" \
  --old "$PS_ROOT/results/extension_final_v4" \
  --out "$RUN_ROOT/primary_v5/provenance_verification.json"
python summarize_revision.py "$RUN_ROOT/primary_v5" \
  --out "$RUN_ROOT/primary_analysis"
```

此脚本先完成 Ball/Pot1 的七个阈值验证并冻结新选值，再执行主对比、三次计时、单独的新阈值测试分支和容差诊断。**主对比始终固定 η=0.01**，不会把扩展网格选出的 η=0.001 偷换进去。

成功标志包括运行根目录 `COMPLETE.json`、`timing/metrics.csv` 的 72 条记录、逐次 `*_certificate.json` 和分析目录 `summary.json`。`verify_provenance.py` 检查与旧实验输入一致性和重复解一致性；换了数据版本或出现超出检查容差的非确定性，应保留失败信息，不能强行标记通过。

配对比较旧／缩放 Huber 停止条件：

```bash
python -u run_paired_scale.py --data "$DATA_ROOT" \
  --reference "$RUN_ROOT/primary_v5" --out "$RUN_ROOT/paired_scale"
python verify_paired_results.py "$RUN_ROOT/paired_scale" "$RUN_ROOT/primary_v5" \
  --out "$RUN_ROOT/paired_verification.json"
```

### 5.5 重跑可控加性污染实验并生成图表

```bash
cd "$PS_ROOT/release_v6_20261020"
python -u run_controlled_lp.py --device cuda:0 --out "$RUN_ROOT/controlled_v6"
python analyze_controlled.py --results "$RUN_ROOT/controlled_v6" \
  --analysis "$RUN_ROOT/controlled_analysis" --figures "$RUN_ROOT/controlled_figures"
python verify_controlled_references.py --results "$RUN_ROOT/controlled_v6" \
  --out "$RUN_ROOT/controlled_references.json"
```

使用 **`run_controlled_lp.py`** 复现论文最终协议。`run_controlled.py` 是保留的 ADMM-only 尝试，历史上因一个 L1 求解未达容差而中止，不能与 LP 完成版混为一谈。

检查 `COMPLETE.json`、280 次求解记录、LP 补全计数和独立参考结果的 `all_passed`。分析器重新生成观测、尺度和角误差，输出完整表格、HTML 报告及 `controlled.png/pdf`；L1 原始对偶迭代未保存，因此分析器检查保存的证书，独立 LP 参考检查是另一项证据。

### 5.6 重跑少光照实验（历史 v4 协议）

`release_v4/run_few_lights.py` 写死了原服务器目录并引用旧运行。为避免改动归档脚本，下面直接调用同一版本的 `load_object` / `run_case`，使用归档中的固定子集和 η，在新目录重跑 360 次求解。需要 CUDA；此处使用 v4 的旧 Huber 停止尺度和 L1 LP 补全，不应计入主实验速度表。

```bash
cd "$PS_ROOT/release_v4"
python -u - <<'PY'
import os, json
from pathlib import Path
import numpy as np
from experiment import setup, load_object, run_case, save
ps = Path(os.environ['PS_ROOT'])
old = ps/'results/extension_final_v4'
protocol = json.loads((old/'frozen_protocol.json').read_text())
eta = json.loads((old/'main/frozen_eta.json').read_text())['eta']
out = setup(Path(os.environ['RUN_ROOT'])/'few_lights_v4')
save(out/'frozen_protocol.json', protocol)
count = 0
for obj in protocol['test']:
    L, Y, gt, mask, hashes = load_object(Path(os.environ['DATA_ROOT'])/obj)
    save(out/f'{obj}_input_hashes.json', hashes)
    for seed in range(5):
        for n in [12, 24, 48]:
            idx = protocol['subsets'][str(seed)][str(n)]
            light = L[idx]
            rank = int(np.linalg.matrix_rank(light))
            assert rank == 3
            meta = dict(object=obj, lights=n, seed=seed,
                        condition=float(np.linalg.cond(light)), rank=rank)
            for method in ['l2','l1','huber']:
                row, _, _ = run_case(out, f'{obj}_m{n}_s{seed}',
                                    light, Y[idx], gt, method, eta, meta)
                assert row['converged'], row
                count += 1
assert count == 360
save(out/'COMPLETE.json', dict(solves=count, all_converged=True))
PY
```

`metrics.csv` 中每个方法／种子／光照数量有八个物体：先平均八个物体的 MAE，再报告五个种子级均值的平均和样本标准差（`ddof=1`）。归档的 `results/extension_final_v4/analysis/summary.json` 提供原论文汇总。新计时不与 ADMM-only 主协议混合。

### 5.7 从已归档结果重绘论文图并编译 PDF

先完成 5.1–5.2。下面使用**已发表的归档结果**复现论文图，不会自动替换为 `new_runs/` 中的新结果。操作只在新解压的工作副本中进行。

```bash
cd "$PS_ROOT/paper_20261017"
python make_qualitative_v6.py
python make_comparison_v6.py --results "$PS_ROOT/results/revision_v5_20261020" \
  --output "$RUN_ROOT/paper_comparison_preview"
# main.tex 引用的最终图已随归档保存；此命令在新目录生成 PDF。
mkdir "$RUN_ROOT/paper_pdf"
tectonic --outdir "$RUN_ROOT/paper_pdf" main.tex
```

需另行安装 Tectonic，首次编译可能需要联网获取 TeX 资源。也可用具备 `newtx`、`natbib`、`IEEEtran.bst` 等依赖的 TeX Live：`latexmk -pdf -outdir="$RUN_ROOT/paper_pdf" main.tex`。输出为 `main.pdf`，应检查为五页、双栏，图表与引用完整。原始下载入口仍是本 README 顶部的最终 PDF。

不要用旧的 `make_figures.py` 更新最终论文：它引用较早的 v4 结果并会重写结果表。最终 Figure 1 使用 `make_qualitative_v6.py`；Figure 2 使用 `make_comparison_v6.py`，其中少光照与合成面板仍读取归档中的固定目录。若要把新运行写入论文，需要显式更新相应数据来源并重新审查表格、图注和协议说明，不能只替换一个文件夹名。

## 6. 数据来源与使用范围

DiLiGenT 数据来自其基准作者，相关文献见 [references.bib](project/photometric_stereo/paper_20261017/references.bib)，下载及来源记录随归档保存。本私有课程仓库不为第三方数据或论文重新授予许可证；本仓库未指定开源许可证。

本项目保留全部 96 张 Bear 图像，划分和预处理与部分已发表协议不同，因此不能直接拿这里的表格与排行榜数值比较。两个验证物体、一个真实数据集及有限合成设置支持上述实验结论，不足以宣称跨材料、跨数据集或所有污染条件的普遍优势。
