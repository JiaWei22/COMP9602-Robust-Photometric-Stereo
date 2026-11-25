# -*- coding: utf-8 -*-
"""Synthetic D-optimal memory selection; no real reconstruction claims.
Run: python memory_selection_demo.py --output path.json
Needs numpy. Equal-cost memory records, fixed independent linear observations.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np


def project_capped_simplex(v, k):
    """Euclidean projection onto 0 <= z <= 1, sum(z) = k."""
    lo, hi = float(v.min() - 1), float(v.max())
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.clip(v - mid, 0, 1).sum() > k:
            lo = mid
        else:
            hi = mid
    return np.clip(v - (lo + hi) / 2, 0, 1)


def objective_gradient(z, info, prior):
    matrix = prior + np.einsum('i,ijk->jk', z, info)
    sign, val = np.linalg.slogdet(matrix)
    if sign <= 0:
        raise ValueError('Information matrix must be positive definite')
    gradient = np.einsum('ab,iba->i', np.linalg.inv(matrix), info)
    return float(val), gradient


def solve_relaxation(info, prior, k, tol=1e-7, max_iter=20000):
    n = len(info)
    z = np.full(n, k / n)
    trace = []
    step = 1.0
    for iteration in range(max_iter):
        val, grad = objective_gradient(z, info, prior)
        # A first-order concavity bound: max feasible g^T(s-z).
        vertex = np.zeros(n)
        vertex[np.argsort(grad)[-k:]] = 1
        gap = max(0.0, float(grad @ (vertex - z)))
        if iteration % 25 == 0 or gap <= tol:
            trace.append({'iteration': iteration, 'objective': val, 'upper_gap': gap})
        if gap <= tol:
            break
        for _ in range(60):
            trial = project_capped_simplex(z + step * grad, k)
            direction = trial - z
            trial_val, _ = objective_gradient(trial, info, prior)
            if trial_val >= val + 1e-4 * float(grad @ direction):
                break
            step *= 0.5
        else:
            raise RuntimeError('Line search failed')
        z = trial
        step = min(step * 1.2, 1e6)
    val, grad = objective_gradient(z, info, prior)
    vertex = np.zeros(n)
    vertex[np.argsort(grad)[-k:]] = 1
    gap = max(0.0, float(grad @ (vertex - z)))
    return z, val, gap, trace, iteration + 1


def score(selected, info, prior):
    z = np.zeros(len(info))
    z[list(selected)] = 1
    return objective_gradient(z, info, prior)[0]


def greedy(info, prior, k):
    chosen = []
    for _ in range(k):
        best = max((i for i in range(len(info)) if i not in chosen),
                   key=lambda i: score(chosen + [i], info, prior))
        chosen.append(best)
    return chosen


def swap_improve(chosen, info, prior):
    chosen = list(chosen)
    while True:
        val = score(chosen, info, prior)
        candidate, best = chosen, val
        for a in chosen:
            for b in range(len(info)):
                if b in chosen:
                    continue
                trial = [x for x in chosen if x != a] + [b]
                result = score(trial, info, prior)
                if result > best + 1e-10:
                    candidate, best = trial, result
        if best <= val + 1e-10:
            return chosen
        chosen = candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=9602)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, d, k = 14, 6, 4
    # Illustrative local linear measurements of a six-dimensional state.
    # These are NOT Jacobians extracted from images or a trained model.
    h = rng.normal(size=(n, 2, d))
    h *= rng.uniform(0.4, 1.5, size=(n, 1, 1))
    info = np.einsum('ira,irb->iab', h, h)
    prior = 0.1 * np.eye(d)
    z, relaxed, gap, trace, iterations = solve_relaxation(info, prior, k)
    rounded = list(np.argsort(z)[-k:])
    chosen = swap_improve(rounded, info, prior)
    exhaustive = max(itertools.combinations(range(n), k),
                     key=lambda s: score(s, info, prior))
    random_scores = [score(rng.choice(n, k, replace=False), info, prior)
                     for _ in range(200)]
    strategies = {
        'fifo': list(range(n-k, n)),
        'individual_trace_topk': list(np.argsort(np.trace(info, axis1=1, axis2=2))[-k:]),
        'greedy_logdet': greedy(info, prior, k),
        'relaxation_topk': rounded,
        'relaxation_topk_plus_swap': chosen,
        'exhaustive_discrete_optimum': list(exhaustive),
    }
    # Analytic-gradient check, genuine feasibility and upper-bound checks.
    check_z = np.full(n, k / n)
    _, analytic = objective_gradient(check_z, info, prior)
    eps = 1e-6
    numerical = np.empty(n)
    for i in range(n):
        direction = np.zeros(n); direction[i] = eps
        numerical[i] = (objective_gradient(check_z+direction, info, prior)[0]
                        - objective_gradient(check_z-direction, info, prior)[0])/(2*eps)
    error = float(np.max(np.abs(analytic-numerical)))
    assert error < 1e-6, error
    assert abs(z.sum()-k) < 1e-8 and z.min() >= -1e-10 and z.max() <= 1+1e-10
    assert gap <= 1e-5, gap
    discrete_best = score(exhaustive, info, prior)
    assert discrete_best <= relaxed + gap + 1e-7
    assert score(chosen, info, prior) >= score(rounded, info, prior)-1e-9
    result = {
        'scope': 'SYNTHETIC ONLY; no image, reconstruction, NVS, or real memory evaluation',
        'seed': args.seed, 'records': n, 'state_dimension': d, 'budget_records': k,
        'relaxation': {'weights': z.tolist(), 'objective': relaxed,
                       'certified_objective_upper_bound': relaxed+gap,
                       'first_order_gap': gap, 'iterations': iterations},
        'strategies': {name: {'ids': list(map(int, ids)), 'logdet': score(ids, info, prior)}
                       for name, ids in strategies.items()},
        'random_200': {'mean_logdet': float(np.mean(random_scores)),
                       'std_logdet': float(np.std(random_scores))},
        'checks': {'gradient_max_abs_error': error, 'budget_sum': float(z.sum()),
                   'exhaustive_discrete_gap_to_bound': relaxed+gap-discrete_best},
        'trace': trace,
    }
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Choose a new output path; preserving existing results')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['scope','strategies','checks']}, indent=2))

if __name__ == '__main__':
    main()
