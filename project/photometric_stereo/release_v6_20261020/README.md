# Controlled corruption extension (v6)

This release copies `release_v5_20261020/solvers.py` unchanged. All outputs require a new directory. It never changes previous data or results.

The frozen full experiment has 5 seeds, 1,024 pixels, 96 lights, Gaussian noise sigma 0.01 and 0.03, and corruption fractions 0, 0.1, 0.2, 0.3. The zero-corruption case is shared rather than duplicated. Positive and symmetric additive corruptions use shared magnitudes uniformly distributed in [0.3,1]; symmetric signs are equally likely ±1. The same seed's clean signal, Gaussian noise, magnitudes, signs and uniform selectors are reused across settings, with nested corruption masks. This gives 70 data settings × 4 estimators = **280 solves**.

Lighting directions and normals lie in independent uniform-solid-angle 25-degree cones about +z, with albedo uniform in [0.5,1]. Clean illumination is positive. Synthetic corruptions are mathematical residual contamination: symmetric contamination may create negative observations, and no clipping is applied. This is not a physical shadow or full rendering model.

The estimators are L2, L1, Huber eta=0.01 (fixed primary) and Huber eta=0.1 (prespecified sensitivity). There is no synthetic threshold tuning. Every method sees the same per-pixel median-absolute-observation normalization. Robust solvers use float64, matched-scale gap tolerance 1e-5, 30,000 iterations and no LP fallback. Uncertified results are retained and abort execution without a completion marker. Recorded times are diagnostics, not a repeated timing benchmark.

Save and report per-seed pixel MAEs, equal-seed means and sample standard deviations, and paired differences against L2. Seed variation is Monte Carlo variability under this generator, not population uncertainty on real objects. Do not claim one estimator dominates every noise/outlier regime.

```bash
python run_controlled.py --device cuda:0 --out /new/unique/run_directory
python run_controlled.py --device cpu --smoke --out /new/unique/smoke_directory
```

The smoke branch uses one distinct seed, 16 pixels, sigma 0.03 and fraction 0.1: 12 solves only. Its results must not enter the paper. All inputs, normalization scales, estimates, angular arrays, certificates, environment/source hashes, metrics, summary and completion marker are retained.
