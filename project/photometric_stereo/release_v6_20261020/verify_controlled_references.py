"""Independent objective checks of completed controlled-corruption outputs.

Uses NumPy/SciPy only (not the experiment solver). Compares objective values,
not normals, because robust optima need not be unique. Never overwrites output.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def huber(r, eta):
    a = np.abs(r)
    return np.where(a <= eta, .5*r*r, eta*a-.5*eta*eta).sum()


def reference(L, y, arm):
    initial = np.linalg.lstsq(L, y, rcond=None)[0]
    if arm == 'l2':
        return initial, {'algorithm': 'numpy.linalg.lstsq', 'valid': True}
    if arm == 'l1':
        m = len(y)
        fit = linprog(np.r_[np.zeros(3), np.ones(m)],
                      A_ub=np.vstack([np.c_[L, -np.eye(m)], np.c_[-L, -np.eye(m)]]),
                      b_ub=np.r_[y, -y], bounds=[(None, None)]*3+[(0, None)]*m,
                      method='highs', options={'primal_feasibility_tolerance': 1e-9,
                                              'dual_feasibility_tolerance': 1e-9})
        if not fit.success:
            raise RuntimeError('Independent HiGHS failure: '+fit.message)
        return fit.x[:3], {'algorithm': 'scipy HiGHS', 'valid': True,
                          'status': int(fit.status)}
    eta = .01 if arm == 'huber_001' else .1
    Q, R = np.linalg.qr(L, mode='reduced')
    # Positive objective scaling and invertible coordinates preserve minimizers.
    def fun(x):
        return huber(y-Q@x, eta)/eta
    def jac(x):
        return -Q.T@np.clip(y-Q@x, -eta, eta)/eta
    fit = minimize(fun, R@initial, jac=jac, method='BFGS',
                   options={'gtol': 1e-10, 'maxiter': 5000})
    gradient = float(np.linalg.norm(jac(fit.x), ord=np.inf))
    # Precision-loss status alone does not invalidate an accurate stationary fit.
    valid = bool(np.isfinite(fit.fun) and np.isfinite(fit.x).all() and gradient <= 1e-6)
    return np.linalg.solve(R, fit.x), {
        'algorithm': 'scipy BFGS with analytic gradient, QR coordinates, loss/eta',
        'valid': valid, 'reported_success': bool(fit.success),
        'status': int(fit.status), 'message': str(fit.message),
        'scaled_gradient_infinity_norm': gradient, 'iterations': int(fit.nit)}


def objective(L, y, g, arm):
    r = y-L@g
    if arm == 'l2':
        return float(.5*np.dot(r, r))
    if arm == 'l1':
        return float(np.abs(r).sum())
    return float(huber(r, .01 if arm == 'huber_001' else .1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.results), Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    complete = json.loads((root/'COMPLETE.json').read_text())
    protocol = json.loads((root/'frozen_protocol.json').read_text())
    if complete.get('smoke_only') or complete.get('solves') != 280 or not complete.get('all_converged'):
        raise ValueError('Requires completed full 280-solve experiment')
    if complete['protocol_sha256'] != sha(root/'frozen_protocol.json'):
        raise ValueError('Protocol hash mismatch')
    observations = sorted(root.glob('*_observations.npz'))
    if len(observations) != 70:
        raise ValueError(f'Expected70datasets, found{len(observations)}')
    with (root/'metrics.csv').open() as stream:
        if len(list(csv.DictReader(stream))) != 280:
            raise ValueError('Unexpected metrics row count')
    # Deterministic first pixel of every dataset; at most20additional polished pixels.
    samples = {p.name.removesuffix('_observations.npz'): [0] for p in observations}
    polished_by_case = {}
    for case in samples:
        cert = json.loads((root/f'{case}_l1_certificate.json').read_text())
        polished_by_case[case] = [int(c['start_pixel'])+int(i)
            for c in cert['chunks'] for i in c.get('lp_polished_indices_within_chunk', [])
            if int(c['start_pixel'])+int(i) != 0]
    extra = 0
    # Round-robin across lexicographically ordered cases, then deeper pixels if needed.
    for offset in range(max((len(v) for v in polished_by_case.values()), default=0)):
        for case, indices in polished_by_case.items():
            if extra == 20:
                break
            if offset < len(indices):
                samples[case].append(indices[offset])
                extra += 1
        if extra == 20:
            break
    rows, hashes = [], {}
    arms = ['l2', 'l1', 'huber_001', 'huber_01']
    for case, indices in samples.items():
        seed = int(case.split('_')[0][1:])
        source = root/f'inputs_seed{seed}.npz'
        obsfile = root/f'{case}_observations.npz'
        with np.load(source) as data:
            L = data['L'].copy()
        with np.load(obsfile) as data:
            Y, scale = data['Y'].copy(), data['scale'].copy()
        if not np.allclose(scale, np.maximum(np.median(np.abs(Y), axis=0), 1e-6), rtol=0, atol=0):
            raise ValueError('Observed-median scale mismatch')
        hashes[source.name], hashes[obsfile.name] = sha(source), sha(obsfile)
        for arm in arms:
            predfile = root/f'{case}_{arm}.npz'
            hashes[predfile.name] = sha(predfile)
            with np.load(predfile) as data:
                prediction = data['g'].copy()
            for pixel in indices:
                y = Y[:, pixel]/scale[pixel]
                gref, detail = reference(L, y, arm)
                p = objective(L, y, prediction[:, pixel], arm)
                pref = objective(L, y, gref, arm)
                scale_constant = (.01 if arm == 'huber_001' else .1) if arm.startswith('huber') else 1.
                discrepancy = (p-pref)/(scale_constant+abs(p)+abs(pref))
                threshold = 1e-10 if arm == 'l2' else 1.1*float(protocol['tolerance'])
                passed = bool(detail['valid'] and np.isfinite(discrepancy)
                              and -1e-8 <= discrepancy <= threshold)
                rows.append(dict(case=case, pixel=pixel, arm=arm,
                    sample_kind='first_pixel' if pixel == 0 else 'LP_polished_extra',
                    saved_objective=p, reference_objective=pref,
                    scaled_objective_discrepancy=float(discrepancy),
                    allowed_upper_discrepancy=threshold, reference=detail, passed=passed))
    result = dict(purpose='Independent numerical objective agreement; no normal-uniqueness claim',
        source_sha256=sha(Path(__file__)), results_directory=str(root.resolve()),
        dataset_count=70, selected_pixel_instances=70+extra, extra_polished_pixel_instances=extra,
        checks=len(rows), all_passed=all(r['passed'] for r in rows),
        maximum_absolute_scaled_discrepancy=max(abs(r['scaled_objective_discrepancy']) for r in rows),
        explanation='Scaled objective discrepancy uses eta+|P|+|Pref| for Huber, 1+|P|+|Pref| otherwise. Bound accommodates declared1e-5 optimization tolerance; BFGS validated by analytic scaled-gradient residual, not success flag alone.',
        input_sha256=hashes, records=rows)
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ['checks', 'all_passed', 'maximum_absolute_scaled_discrepancy']}))
    if not result['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
