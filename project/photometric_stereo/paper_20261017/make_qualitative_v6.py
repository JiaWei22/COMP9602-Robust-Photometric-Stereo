"""Create a separate compact montage preview from verified, frozen figure data."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
F = P / "figures"
O = F / "revision_v6_20261020"
O.mkdir(exist_ok=True)
M = P.parent / "results/revision_v5_20261020/timing/metrics.csv"
rows = list(csv.DictReader(M.open()))
metrics = {(r["object"], r["method"]): r for r in rows if r["repeat"] == "0"}
plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
fig = plt.figure(figsize=(7, 3.3))
gs = fig.add_gridspec(3, 7, left=.055, right=.993, top=.87, bottom=.12,
                      hspace=.22, wspace=.035)
fig.text(.32, .975, "Surface normals", ha="center", va="top", fontsize=9)
fig.text(.80, .975, "Angular error", ha="center", va="top", fontsize=9)
files = [M]
for i, obj in enumerate(["bearPNG", "cowPNG", "harvestPNG"]):
    gp = F / "figdata" / f"{obj}_geometry.npz"
    files.append(gp)
    geo = np.load(gp)
    mask, gt = geo["mask"], geo["truth"]
    norm = np.linalg.norm(gt, axis=0)
    valid = np.isfinite(gt).all(0) & (norm > 1e-8)
    gtn = np.zeros_like(gt)
    gtn[:, valid] = gt[:, valid] / norm[valid]
    yy, xx = np.where(mask)
    crop = (slice(max(0, yy.min()-3), min(mask.shape[0], yy.max()+4)),
            slice(max(0, xx.min()-3), min(mask.shape[1], xx.max()+4)))

    def rgb(n, ok):
        out = np.ones((*mask.shape, 3))
        colors = np.clip((n.T+1)/2, 0, 1)
        colors[~ok] = 1
        out[mask] = colors
        return out[crop]

    ax = fig.add_subplot(gs[i, 0])
    ax.imshow(rgb(gtn, valid))
    ax.axis("off")
    ax.text(-.17, .5, obj.removesuffix("PNG").capitalize(), rotation=90,
            ha="center", va="center", transform=ax.transAxes, fontsize=8.5)
    if i == 0:
        ax.set_title("GT", fontsize=8.5, pad=3)
    for j, (method, name) in enumerate(zip(["l2", "l1", "huber"], ["L2", "L1", "Huber"])):
        fp = P.parent / "results/revision_v5_20261020/timing" / f"{obj}_r0_{method}.npz"
        files.append(fp)
        raw = np.load(fp)
        g = raw["g"]
        length = np.linalg.norm(g, axis=0)
        ok = np.isfinite(g).all(0) & (length > 1e-12)
        nn = np.zeros_like(g)
        nn[:, ok] = g[:, ok] / length[ok]
        a = np.full(g.shape[1], np.nan)
        a[valid] = np.degrees(np.arccos(np.clip((nn[:, valid]*gtn[:, valid]).sum(0), -1, 1)))
        a[valid & ~ok] = 180
        assert np.allclose(a, raw["angles"], atol=1e-8, equal_nan=True)
        assert abs(np.nanmean(a)-float(metrics[obj, method]["mae"])) < 1e-8
        ax = fig.add_subplot(gs[i, j+1])
        ax.imshow(rgb(nn, ok))
        ax.axis("off")
        if i == 0:
            ax.set_title(name, fontsize=8.5, pad=3)
        amap = np.full(mask.shape, np.nan)
        amap[mask] = a
        ax = fig.add_subplot(gs[i, j+4])
        im = ax.imshow(amap[crop], cmap="magma", vmin=0, vmax=60)
        ax.axis("off")
        if i == 0:
            ax.set_title(name, fontsize=8.5, pad=3)
        ax.text(.5, -.025, f"{np.nanmean(a):.2f}°", transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
cax = fig.add_axes([.61, .038, .30, .017])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 20, 40, 60])
cb.ax.tick_params(labelsize=7, length=2, pad=1)
fig.text(.59, .046, "Error (°)", ha="right", va="center", fontsize=8)
fig.savefig(O / "qualitative_compact.png", dpi=300)
fig.savefig(O / "qualitative_compact.pdf", dpi=300)
(O / "source_manifest.json").write_text(json.dumps(
    {str(f.relative_to(P.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, indent=2))
print(O)
