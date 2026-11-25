"""Independently reconstruct inputs/metrics and audit certificates before plotting."""
import os
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--figures', required=True, type=Path)
    args = parser.parse_args()
    root = args.results
    complete = json.loads((root/'COMPLETE.json').read_text())
    protocol = json.loads((root/'frozen_protocol.json').read_text())
    assert complete['solves'] == 280 and complete['all_converged'] and not complete['smoke_only']
    assert complete['protocol_sha256'] == sha(root/'frozen_protocol.json')
    assert protocol['seeds'] == list(range(5)) and protocol['pixels'] == 1024
    assert protocol['noise_sigma'] == [.01, .03] and protocol['tolerance'] == 1e-5
    assert protocol['matched_scale']
    lp_enabled = protocol['lp_polish']
    arms = ['l2', 'l1', 'huber_001', 'huber_01']
    names = dict(zip(arms, ['L2', 'L1', 'Huber 0.01', 'Huber 0.1']))
    rows = list(csv.DictReader((root/'metrics.csv').open()))
    assert len(rows) == 280
    expected = {(seed, sigma, kind, float(p), arm)
                for seed in range(5) for sigma in [.01, .03]
                for kind, p in protocol['cases'] for arm in arms}
    observed = {(int(r['seed']), float(r['sigma']), r['corruption'], float(r['fraction']), r['arm']) for r in rows}
    assert observed == expected and len(observed) == 280
    inputs = {}
    dependencies = {}
    for seed in range(5):
        file = root/f'inputs_seed{seed}.npz'
        dependencies[file.name] = sha(file)
        audit = json.loads((root/f'inputs_seed{seed}_audit.json').read_text())
        assert audit['sha256'] == dependencies[file.name]
        data = dict(np.load(file))
        assert all(np.isfinite(v).all() for v in data.values())
        assert data['L'].shape == (96, 3) and data['truth'].shape == (3, 1024)
        assert np.linalg.matrix_rank(data['L']) == 3
        assert np.allclose(np.linalg.norm(data['L'], axis=1), 1, atol=1e-12)
        assert np.allclose(np.linalg.norm(data['truth'], axis=0), 1, atol=1e-12)
        assert data['clean'].min() > 0
        assert np.allclose(data['clean'], np.einsum('ij,jk->ik', data['L'],
                           data['truth']*data['albedo'], optimize=False), atol=1e-14)
        inputs[seed] = data
    max_metric_difference = 0.
    max_angle_difference = 0.
    certificates = []
    total_lp_pixels = 0
    lp_cases = 0
    verified_cases = set()
    for row in rows:
        seed, sigma, p = int(row['seed']), float(row['sigma']), float(row['fraction'])
        kind, arm = row['corruption'], row['arm']
        # Original filenames use integer zero for the shared clean case.
        ptext = '0' if p == 0 else str(p)
        case = f's{seed}_sigma{sigma}_{kind}_p{ptext}'
        data = inputs[seed]
        observation_path = root/f'{case}_observations.npz'
        if case not in verified_cases:
            obs = dict(np.load(observation_path))
            corruption = (data['selector'] < p)*data['amplitude']
            if kind == 'symmetric':
                corruption *= data['sign']
            expected_y = data['clean'] + sigma*data['noise'] + corruption
            assert np.array_equal(obs['Y'], expected_y)
            assert np.array_equal(obs['scale'], np.maximum(np.median(abs(expected_y), axis=0), 1e-6))
            assert abs(float(row['observed_fraction'])-np.mean(data['selector'] < p)) < 1e-15
            assert abs(float(row['negative_observation_fraction'])-np.mean(expected_y < 0)) < 1e-15
            dependencies[observation_path.name] = sha(observation_path)
            verified_cases.add(case)
        estimate_path = root/f'{case}_{arm}.npz'
        result = dict(np.load(estimate_path))
        g = result['g']
        assert g.shape == (3, 1024) and np.isfinite(g).all()
        lengths = np.linalg.norm(g, axis=0)
        assert (lengths > 1e-12).all()
        cosine = np.sum((g/lengths)*(data['truth']/np.linalg.norm(data['truth'], axis=0)), axis=0)
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        difference = float(np.max(abs(angle-result['angles'])))
        max_angle_difference = max(max_angle_difference, difference)
        assert difference < 1e-8
        metrics = {'mae': angle.mean(), 'median': np.median(angle), 'p90': np.percentile(angle, 90),
                   **{f'below_{t}': np.mean(angle<t) for t in [11.25, 22.5, 30]}}
        for key, value in metrics.items():
            difference = abs(float(row[key])-value)
            max_metric_difference = max(max_metric_difference, difference)
            assert difference < 1e-8
        assert row['converged'].lower() == 'true' and float(row['failure_rate']) == 0
        assert int(row['evaluated_pixels']) == 1024 and int(row['invalid_gt_pixels']) == 0
        cert_path = root/f'{case}_{arm}_certificate.json'
        cert = json.loads(cert_path.read_text())
        assert cert['converged'] and cert['matched_scale'] and cert['tol'] == 1e-5
        assert cert['dtype'] == 'float64' and cert['max_iter'] == 30000
        assert sum(c['pixels'] for c in cert['chunks']) == 1024
        assert abs(cert['seconds']-float(row['seconds'])) < 1e-12
        case_lp_pixels = sum(c.get('lp_polished_pixels', 0) for c in cert['chunks'])
        total_lp_pixels += case_lp_pixels
        lp_cases += case_lp_pixels > 0
        if 'lp_polished_pixels' in row:
            assert int(row['lp_polished_pixels']) == case_lp_pixels
        for chunk in cert['chunks']:
            assert chunk['converged']
            if arm == 'l2':
                assert chunk['max_stationarity'] < 1e-8
            else:
                assert -1e-8 <= chunk['max_relative_gap'] <= 1e-5
                assert chunk['unconverged_fraction'] == 0
                assert chunk['lp_polished_pixels'] == 0 or (arm == 'l1' and lp_enabled)
                assert chunk['lp_polished_pixels'] == len(chunk['lp_polished_indices_within_chunk'])
                assert 0 < chunk['iterations'] <= 30000
                assert chunk['history'][-1]['max_relative_gap'] == chunk['max_relative_gap']
        certificates.append(dict(case=case, arm=arm,
                                 max_gap=max(c.get('max_relative_gap', 0) for c in cert['chunks'])))
        dependencies[estimate_path.name] = sha(estimate_path)
        dependencies[cert_path.name] = sha(cert_path)
        row['_mae'] = float(angle.mean())
    summary = []
    for sigma in [.01, .03]:
        for kind, p in protocol['cases']:
            for arm in arms:
                subset = sorted([r for r in rows if (float(r['sigma']), r['corruption'],
                                float(r['fraction']), r['arm']) == (sigma, kind, float(p), arm)],
                                key=lambda r: int(r['seed']))
                assert len(subset) == 5
                values = np.array([r['_mae'] for r in subset])
                summary.append(dict(sigma=sigma, corruption=kind, fraction=p, arm=arm,
                                    mae_mean=float(values.mean()), mae_seed_sd=float(values.std(ddof=1)),
                                    per_seed_mae=values.tolist()))
    if lp_enabled:
        assert complete['total_lp_polished_pixels'] == total_lp_pixels
    original_summary = json.loads((root/'summary.json').read_text())
    for s in summary:
        original = next(x for x in original_summary if all(x[k] == s[k] for k in
                        ['sigma', 'corruption', 'fraction', 'arm']))
        assert abs(original['mae_mean']-s['mae_mean']) < 1e-8
        assert abs(original['mae_seed_sd']-s['mae_seed_sd']) < 1e-8
    args.analysis.mkdir(parents=True, exist_ok=False)
    args.figures.mkdir(parents=True, exist_ok=False)
    write_json(args.analysis/'verified_summary.json', summary)
    write_json(args.analysis/'independent_audit.json', dict(
        all_passed=True, verified_solves=280, verified_observation_settings=len(verified_cases),
        lp_polished_pixel_solve_instances=total_lp_pixels, solves_using_lp=lp_cases,
        input_reconstruction='exact equality from saved shared random draws',
        max_angle_difference=max_angle_difference, max_metric_difference=max_metric_difference,
        certificate_check='All saved stopping certificates checked against specified tolerances; dual iterates are not saved, so this does not independently recompute L1 dual gaps.',
        source_sha256=sha(Path(__file__)), certificates=certificates))
    dependencies.update({name: sha(root/name) for name in
                        ['metrics.csv', 'summary.json', 'COMPLETE.json', 'frozen_protocol.json', 'environment.json']})
    write_json(args.analysis/'input_manifest_sha256.json', dependencies)
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
                         'legend.fontsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    colors = ['#4477AA', '#EE7733', '#228833', '#AA3377']
    markers = ['o', 's', '^', 'D']
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.55), sharey=True)
    for axis, kind, title in zip(axes, ['positive', 'symmetric'],
                                ['(a) Positive additive outliers', '(b) Symmetric additive outliers']):
        for arm, color, marker in zip(arms, colors, markers):
            entries = [next(s for s in summary if s['sigma'] == .03 and s['arm'] == arm and
                           s['fraction'] == p and s['corruption'] == ('none' if p == 0 else kind))
                       for p in [0, .1, .2, .3]]
            axis.errorbar([0, .1, .2, .3], [s['mae_mean'] for s in entries],
                          yerr=[s['mae_seed_sd'] for s in entries], color=color, marker=marker,
                          markersize=3.7, linewidth=1.2, capsize=2, label=names[arm])
        axis.set_title(title)
        axis.set_xlabel('Corruption probability')
        axis.set_xticks([0, .1, .2, .3])
        axis.grid(alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean angular error (degrees)')
    axes[1].legend(loc='upper left', frameon=False)
    fig.tight_layout(pad=.8)
    fig.savefig(args.figures/'controlled.pdf')
    fig.savefig(args.figures/'controlled.png', dpi=230)
    plt.close(fig)
    caption = ('Controlled synthetic regression at Gaussian noise standard deviation 0.03 in absolute '
               'intensity units. Points and error bars are means and sample standard deviations over five '
               'independent seeds, each with 1,024 pixels and 96 lights. Corruption masks are nested and '
               'shared across estimators. The zero-corruption setting is shared by both panels. Huber '
               'thresholds 0.01 and 0.1 are fixed before evaluation. Symmetric contamination may produce '
               'negative observations; it models residual contamination rather than physical shadows.')
    (args.figures/'controlled_caption.txt').write_text(caption)
    write_json(args.figures/'controlled_metadata.json', dict(
        input_results=str(root.resolve()), summary_sha256=sha(args.analysis/'verified_summary.json'),
        source_sha256=sha(Path(__file__)), caption=caption))
    table = []
    for sigma in [.01, .03]:
        for kind, p in protocol['cases']:
            vals = [next(s for s in summary if (s['sigma'], s['corruption'], s['fraction'], s['arm'])
                         == (sigma, kind, p, arm)) for arm in arms]
            table.append(f'<tr><td>{sigma}</td><td>{kind}</td><td>{p}</td>' +
                         ''.join(f'<td>{s["mae_mean"]:.4f} ± {s["mae_seed_sd"]:.4f}</td>' for s in vals)+'</tr>')
    body = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>受控异常实验</title>
    <style>body{{max-width:1080px;margin:36px auto;font:16px/1.6 system-ui;color:#17212b}}
    table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ddd;padding:9px;text-align:right}}
    th{{background:#eef3f6}}img{{width:100%}}code{{background:#eee}}</style>
    <h1>受控异常实验：完整结果与核验</h1>
    <p>完成并核验280次求解：5个随机种子、每个1024像素、96个光照；噪声标准差0.01/0.03；
    正异常和对称异常概率0/0.1/0.2/0.3。零异常场景只运行一次，两个类型共享。</p>
    <p>采用与真实数据一致的逐像素观测中位绝对值归一化。Huber阈值0.01是固定主设置，
    0.1是预先指定的敏感性设置，没有根据这些结果调参。全部鲁棒求解使用同尺度gap容差10⁻⁵，
    迭代上限30000。L1在上限后对未认证像素采用相同目标的HiGHS线性规划补充求解，
    重新计算间隙：共{total_lp_pixels}个像素求解实例、涉及{lp_cases}次求解。
    这些计数包括不同实验条件下重复出现的像素。所有结果均达到记录的停止条件。</p>
    <img src="{html.escape(os.path.relpath((args.figures/'controlled.png').resolve(), args.analysis.resolve()))}">
    <p>{html.escape(caption)}</p>
    <h2>完整结果</h2><p>单位：度；均值 ± 五个种子的样本标准差。标准差表示该生成模型下的蒙特卡洛波动，
    不是实际物体总体的置信区间。</p>
    <table><thead><tr><th>σ</th><th>异常类型</th><th>概率</th>
    {''.join('<th>'+names[a]+'</th>' for a in arms)}</tr></thead><tbody>{''.join(table)}</tbody></table>
    <h2>解释边界</h2><p>该实验隔离高斯噪声与残差异常的作用，不能代表完整真实成像。
    对称异常可能产生负强度；它不是物理阴影模型。所有耗时仅作诊断，不进行单次运行速度排名。
    Huber两种阈值不应在每个场景择优合并成一条结果。</p>
    <h2>独立核验</h2><p>重建70组观测及归一化尺度并逐元素核对；根据280组法线重新计算误差及统计量，
    检查证书、迭代上限、LP补充求解计数和文件哈希。最大角度差{max_angle_difference:.3g}度。
    原始对偶变量未保存，因此证书核验不等同于独立重算全部L1对偶间隙。</p></html>"""
    (args.analysis/'CONTROLLED_RESULTS_REPORT.html').write_text(body)
    print(json.dumps(dict(verified=280, analysis=str(args.analysis), figures=str(args.figures))))


if __name__ == '__main__':
    main()
