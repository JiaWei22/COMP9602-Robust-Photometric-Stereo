# Revision experiments (20 October 2026)

This release is an additive sensitivity experiment. All previous data/results remain untouched.

- `solvers.py`: v4 algorithm with default L1 ADMM cap restored to 30,000 and LP disabled, matching original 96-light comparison; optional matched loss scale changes the certificate denominator, not the iterates at a fixed iteration count.
- `verify_revision.py`: independent NumPy least squares, SciPy HiGHS L1, and BFGS Huber references (five eta values, both certificate scales), plus explicit rescaled-dual identity checks. `verification_gpu.json` is the successful Huawei V100S verification; `verification_cpu.json` is local macOS verification of earlier cap defaults (do not use it to certify final L1 defaults).
- `run_revision.py`: creates new output directory with `exist_ok=False`. Full validation on Ball/Pot1 at seven eta values, freezes selected eta before loading any test object. Primary eight-object, three-repeat timing remains at eta=.01 so only Huber certificate scale changes. The new validation-selected eta has a separate Huber-only test sensitivity arm. Tolerance diagnostics use a seeded uniform foreground subset of 1,024 pixels/object; none are selected using ground truth or error.
- Primary Huber objective is F/eta, with feasible scaled dual q=u/eta and Dscaled=y^Tq-eta||q||²/2. Its relative gap is (P-D)/(eta+|P|+|D|). L1 retains (P-D)/(1+|P|+|D|). Same numerical gap tolerance still does not imply identical angular-error guarantees or optimal algorithms.
- Each history entry's elapsed_seconds is cumulative solve-call wall time, including certificates and device synchronization implicit in scalar extraction. One chunk is used for diagnostic subsets. Timings remain implementation-specific; source preparation, transfers and certificates are included, but preprocessing/loading/evaluation/saving are excluded.
- Validation uses ground-truth labels only to score candidate eta values; all preprocessing uses observations alone. The newly selected eta is still grid-boundary if flagged, and neighboring near-ties must not be advertised as a precise optimal threshold.

Remote launch (the destination must not exist):

```sh
../runtime/bin/python verify_revision.py --device cuda:0 --out verification_gpu.json
../runtime/bin/python -u run_revision.py --data ../data/pmsData --out ../runs/revision_v5_20261020 --device cuda:0
```

Only GPU 0 was selected after a read-only check showed all GPUs idle and no project jobs. Existing jobs were neither stopped nor modified. The runtime is the existing isolated project runtime. The remote hostname/project path were verified after the user supplied the updated address.

## Contemporaneous paired stopping-scale control

`run_paired_scale.py` creates the separate `revision_v5_paired_20261020` run. At fixed eta=.01, each of eight full objects receives three repetitions of both legacy and matched Huber stopping criteria. The order alternates by object/repeat; both variants receive warm-up. Solver code, data, device and iteration rule are identical. This controls session effects when assessing the cost of the stricter certificate, while the primary142run compares different loss/solver choices.

`verify_paired_results.py` independently audits source hash equality, input manifests, repeated estimates, equality to primary matched estimates, and the expected fact that the stricter matched certificate never stops in fewer iterations.
