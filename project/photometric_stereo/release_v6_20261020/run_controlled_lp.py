"""Frozen controlled-corruption experiment; every invocation requires a new output."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from solvers import solve, evaluate


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(seed, pixels):
    rng = np.random.default_rng(seed)
    def cone(count):
        azimuth = rng.uniform(0, 2*np.pi, count)
        cosine = rng.uniform(np.cos(np.deg2rad(25)), 1, count)
        sine = np.sqrt(1-cosine*cosine)
        return np.stack([sine*np.cos(azimuth), sine*np.sin(azimuth), cosine])
    L = cone(96).T
    truth = cone(pixels)
    albedo = rng.uniform(.5, 1, (1, pixels))
    clean = np.einsum('ij,jk->ik', L, truth*albedo, optimize=False)
    if not np.isfinite(clean).all() or clean.min() <= 0:
        raise RuntimeError('Invalid clean illumination')
    return dict(L=L, truth=truth, albedo=albedo, clean=clean,
                noise=rng.normal(size=clean.shape),
                selector=rng.random(clean.shape),
                amplitude=rng.uniform(.3, 1, clean.shape),
                sign=rng.choice([-1., 1.], size=clean.shape))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true',
                        help='Separate 16-pixel, one-seed CPU/code check; not a paper experiment.')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    pixels = 16 if args.smoke else 1024
    seeds = [96020] if args.smoke else list(range(5))
    sigmas = [.03] if args.smoke else [.01, .03]
    fractions = [.1] if args.smoke else [.1, .2, .3]
    cases = [('none', 0)] + [(kind, p) for kind in ['positive', 'symmetric'] for p in fractions]
    arms = [('l2', 'l2', .01), ('l1', 'l1', .01),
            ('huber_001', 'huber', .01), ('huber_01', 'huber', .1)]
    expected = len(seeds)*len(sigmas)*len(cases)*len(arms)
    protocol = dict(
        purpose='Controlled estimator sensitivity, not photorealistic image simulation or timing benchmark',
        smoke_only=args.smoke, seeds=seeds, pixels=pixels, lights=96,
        noise_sigma=sigmas, cases=cases, arms=arms, expected_solves=expected,
        generation='Independent uniform-solid-angle 25-degree +z lighting and normal cones; albedo U[.5,1]',
        noise='Independent standard normal matrix shared across sigma/corruption cases within each seed; sigma and outlier amplitude are absolute original-intensity units, not relative to albedo',
        corruption='B=(U<p), nested; positive adds B*A, symmetric adds B*A*S; A~U[.3,1], S uniform {-1,+1}',
        preprocessing='No clipping or quantization; divide each observed pixel by max(median(abs(Y)),1e-6)',
        caveat='Symmetric additive corruption may produce negative synthetic intensities; this isolates linear-regression contamination, not a physical shadow model.',
        threshold_selection='None; .01 fixed real-data primary threshold, .1 prespecified sensitivity; no synthetic validation/tuning',
        tolerance=1e-5, matched_scale=True, max_iter=30000, l1_admm_cap=30000,
        lp_polish=True, dtype='float64', chunk=8192,
        evaluation='Pixel mean angular error per seed; equal-seed mean and sample SD, paired differences; seeds are Monte Carlo realizations, not population confidence intervals.',
        timing='Recorded only for diagnostics; no speed ranking from these single runs',
        fallback_rationale='An initial ADMM-only run failed the strict tolerance at 30000 iterations; resolve only uncertified L1 pixels with the same-objective HiGHS LP, then recompute the gap. Previous failed run preserved.',
        stopping='Abort without COMPLETE on any uncertified solve; save failed result/certificate first')
    save(out/'frozen_protocol.json', protocol)
    save(out/'environment.json', dict(
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        device=args.device, gpu=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else None,
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}))
    rows = []
    for seed in seeds:
        data = generate(seed, pixels)
        input_path = out/f'inputs_seed{seed}.npz'
        np.savez_compressed(input_path, **data)
        save(out/f'inputs_seed{seed}_audit.json', dict(
            sha256=digest(input_path), lighting_rank=int(np.linalg.matrix_rank(data['L'])),
            lighting_condition=float(np.linalg.cond(data['L'])),
            min_clean_intensity=float(data['clean'].min())))
        for sigma in sigmas:
            for kind, p in cases:
                mask = data['selector'] < p
                corruption = mask*data['amplitude']
                if kind == 'symmetric':
                    corruption = corruption*data['sign']
                Y = data['clean'] + sigma*data['noise'] + corruption
                scale = np.maximum(np.median(np.abs(Y), axis=0), 1e-6)
                normalized = Y/scale
                case = f's{seed}_sigma{sigma}_{kind}_p{p}'
                # Input draws plus these arrays exactly identify solver inputs.
                np.savez_compressed(out/f'{case}_observations.npz', Y=Y, scale=scale)
                for arm, method, eta in arms:
                    g, cert = solve(data['L'], normalized, method, eta=eta,
                                    device=args.device, tol=1e-5, max_iter=30000,
                                    matched_scale=True, l1_admm_cap=30000, lp_polish=True)
                    metrics, angles = evaluate(g, data['truth'])
                    save(out/f'{case}_{arm}_certificate.json', cert)
                    np.savez_compressed(out/f'{case}_{arm}.npz', g=g, angles=angles)
                    row = dict(seed=seed, sigma=sigma, corruption=kind, fraction=p,
                               arm=arm, method=method, eta=eta if method == 'huber' else '',
                               observed_fraction=float(mask.mean()),
                               negative_observation_fraction=float((Y < 0).mean()),
                               **metrics, seconds=cert['seconds'], converged=cert['converged'],
                               lp_polished_pixels=sum(c.get('lp_polished_pixels', 0) for c in cert['chunks']))
                    with (out/'metrics.csv').open('a', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        if not rows:
                            writer.writeheader()
                        writer.writerow(row)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if not cert['converged']:
                        save(out/'FAILED.json', dict(case=case, arm=arm, completed=len(rows)))
                        raise RuntimeError(f'Uncertified solve: {case} {arm}')
        save(out/'progress.json', dict(last_completed_seed=seed, completed_solves=len(rows)))
    assert len(rows) == expected and all(r['converged'] for r in rows)
    summary = []
    for sigma in sigmas:
        for kind, p in cases:
            for arm, _, _ in arms:
                group = [r for r in rows if (r['sigma'], r['corruption'], r['fraction'], r['arm']) == (sigma, kind, p, arm)]
                values = np.array([r['mae'] for r in group])
                paired = [r['mae']-next(t['mae'] for t in rows if
                          (t['seed'], t['sigma'], t['corruption'], t['fraction'], t['arm']) ==
                          (r['seed'], sigma, kind, p, 'l2')) for r in group]
                summary.append(dict(sigma=sigma, corruption=kind, fraction=p, arm=arm,
                                    seeds=len(values), mae_mean=float(values.mean()),
                                    mae_seed_sd=float(values.std(ddof=1)) if len(values)>1 else None,
                                    paired_mae_minus_l2=paired))
    save(out/'summary.json', summary)
    save(out/'COMPLETE.json', dict(solves=len(rows), all_converged=True, smoke_only=args.smoke,
                                  total_lp_polished_pixels=sum(r['lp_polished_pixels'] for r in rows),
                                  protocol_sha256=digest(out/'frozen_protocol.json')))


if __name__ == '__main__':
    main()
