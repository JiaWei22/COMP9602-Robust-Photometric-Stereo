# Literature and contribution evidence

Date: 2026-10-17. Basis: fresh primary-source browsing and contribution comparison, using the academic-paper-writing runtime adapter; no separate research-lit or novelty-check skill was available. Target: five-page double-column COMP9602 application/case-study report, not a claim of a new photometric-stereo method.

## Discovery routes

Queries: “Woodham 1980 Photometric method for determining surface orientation”; “Ikehata Wipf Matsushita Aizawa 2012 Robust Photometric Stereo using Sparse Regression pdf”; “Shi Mo Wu Duan Yeung Tan benchmark dataset evaluation TPAMI 2019”; “Huber 1964 robust estimation location parameter”; “O Donoghue Candes adaptive restart accelerated gradient schemes”. Followed author-hosted PDFs, Stanford author pages, Microsoft Research publication page, official DiLiGenT page, CVF proceedings, and the original publisher DOI.

## Closest-prior comparison

| Citation and primary source | Relevant result and overlap | Remaining distinction / caution |
|---|---|---|
| [Woodham 1980](https://www.cs.ubc.ca/~woodham/papers/Woodham80c.pdf) | Fixed-view, varying-light recovery of surface orientation is the classical setup. | The present study compares losses and numerical implementations; the imaging principle is not new. |
| [Huber 1964](https://doi.org/10.1214/aoms/1177703732) | Classical robust estimation citation for the quadratic-linear loss. | No new loss is claimed. Publisher full text was inaccessible in this session; do not attribute a new photometric-stereo guarantee or a particular optimization solver to this paper. Metadata is consistent with established bibliographic records. |
| [Ikehata et al. 2012](https://satoshi-ikehata.github.io/SBLPS_cvpr2012.pdf) | Eq. (7) models per-pixel data as known lighting times scaled normal plus sparse additive error; the following paragraph explicitly discusses replacing L0 with L1. This substantially overlaps the present Huber sparse-error formulation. Their main solver uses sparse Bayesian learning, with a nonconvex underlying objective. | Our study restricts itself to standard convex alternatives, numerical optimality diagnostics, and a controlled implementation comparison. Neither sparse errors nor the L1 relaxation is a novel contribution. No SBL baseline was run here. |
| [Shi et al. 2019, official dataset page](https://sites.google.com/site/photometricstereodata/single) | DiLiGenT supplies calibrated light directions, RGB intensities, masks, and ground-truth normals for ten 96-light objects. The page specifies per-channel light-intensity normalization and requests the TPAMI 2019 citation. | Our two-validation/eight-test split is internal to the public main dataset, not the separate official hidden-ground-truth test set. All 96 bear images and custom preprocessing prevent direct leaderboard claims. |
| [Boyd and Vandenberghe 2004](https://web.stanford.edu/~boyd/cvxbook/) | Standard convex analysis, duality and KKT foundations. | Our derivations instantiate established tools; they are not new convexity or duality theorems. |
| [Boyd et al. 2011](https://web.stanford.edu/~boyd/papers/admm_distr_stats.html) | ADMM and its least-absolute-deviations formulation support the L1 solver. | Cite the method rather than asserting our implementation invents ADMM. Official author page uses 2011, although the PDF header labels its journal volume 2010. |
| [O’Donoghue and Candès 2015](https://candes.su.domains/publications/downloads/adap_restart_paper.pdf) | Gradient and function restart strategies are established. Section 3.2 provides the gradient restart test; later analysis is qualified by quadratic/local behavior. | Applying per-pixel restart after QR reparameterization is an implementation choice. Do not claim global strong convexity or an unconditional accelerated rate for the resulting Huber implementation. Author page confirms the 2015 journal publication; the accessible PDF is the 2012 preprint. |

## Novelty verdict

**weak as a new model/algorithm; clear as a bounded course case-study distinction.** Within the inspected sources, the underlying model and optimization ingredients are established. The paper should state its contribution as a reproducible, numerically checked comparison of L2/L1/Huber under a fixed protocol. This is a contribution-scope judgment, not a global novelty search or SOTA assessment.

## Suggested concise related-work paragraph

Photometric stereo estimates orientation from images acquired under varying illumination at a fixed viewpoint (Woodham). Robust estimation reduces the influence of departures from a simplified reflectance model (Huber). Ikehata et al. cast calibrated photometric stereo as sparse regression and explicitly consider a convex L1 relaxation before developing a Bayesian alternative. The present work revisits standard convex formulations rather than introducing a new reflectance model. It uses convex duality, ADMM, and accelerated gradient with restart as established numerical tools, and evaluates accuracy and computational trade-offs on an internal validation/test split of DiLiGenT.

## Citation and claim fixes

- Cite Ikehata at the sparse-error model, not only in the introduction.
- Cite the TPAMI version with authors Shi, Mo, Wu, Duan, Yeung, Tan; CVPR 2016 has a different author order.
- Use “held-out objects from the public main dataset” rather than “official DiLiGenT test set”.
- Limit the speed conclusion to current solvers, hardware and timing scope; no universal Huber speed claim.
- Do not interpret optimization-gap tolerance as a normal-error bound.
- Source-access limitations: Huber original publisher text and IEEE TPAMI full text were blocked. Official DiLiGenT metadata was available; its CVPR predecessor was used for supplementary structure inspection. No unseen full-text claim is required for the paper.
