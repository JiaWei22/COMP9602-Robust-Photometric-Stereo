# COMP9602 — Robust Calibrated Photometric Stereo

Course project comparing L2, L1 and Huber convex regression for surface-normal estimation under known illumination.

## Paper and browsable materials
- [Final five-page English paper](project/photometric_stereo/paper_20261017/output/pdf/COMP9602_Robust_Photometric_Stereo.pdf)
- [LaTeX source](project/photometric_stereo/paper_20261017/main.tex)
- [Experiment code](project/photometric_stereo/release_v6_20261020/)
- [Experiment and revision report](project/photometric_stereo/ITERATION_V6_REPORT_20261020.html)
- [Original project plan](project/photometric_stereo_plan/)

## Complete data and results
The [complete-project-2026-11-25 Release](https://github.com/JiaWei22/COMP9602-Robust-Photometric-Stereo/releases/tag/complete-project-2026-11-25) contains **two complementary archives**. Download and extract both in the same directory:

```sh
tar -xzf COMP9602-complete-project.tar.gz
tar -xzf COMP9602-recovered-results.tar.gz
```

Together they preserve the local dataset copy, all experiment outputs, raw arrays, numerical certificates, figures, reports, mathematical derivations, manuscript versions and original source packages under `comp9602_project/`. The second archive contains two historical NPZ results recovered from the original Huawei Cloud run because local reads failed; both SHA-256 hashes were verified against the server. See `RECOVERY_MANIFEST.json` for provenance. Original local files were not overwritten.

The repository's `FILE_MANIFEST.json` and the Release's `COMPLETE_FILE_MANIFEST.json` record every included original file, byte count, SHA-256 and archive assignment. The manifest inside the main archive describes that archive alone. `SHA256SUMS.txt` verifies both downloads. `EXCLUDED_RUNTIME_FILES.json` lists excluded reinstallable Python environments, compiled caches, OS metadata and bundled Tectonic executable. No original project files were deleted or changed during export.

## Reproduction
Use Python with numpy, scipy, torch, matplotlib and opencv-python; existing frozen environment records accompany the results. See the release-specific README files for the distinct protocols. New experiment output directories must not already exist. Compile the manuscript with Tectonic or a suitable LaTeX installation.

The primary real-data experiment uses eta=0.01, float64, rescaled Huber primal-dual stopping and repeated GPU timing. The controlled additive-contamination study contains 280 solves and 360 independent reference checks. Historical protocols remain explicitly separate.

## Data provenance and scope
DiLiGenT data originate from the benchmark authors; source manifests and download scripts are preserved. This private archive does not assign a new license to third-party data or papers. Consult the dataset's original terms before redistribution. Results describe established convex estimators and these tested implementations; no new method or general recovery guarantee is claimed.
