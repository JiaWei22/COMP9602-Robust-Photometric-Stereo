"""Plot completed v5 measurements into new assets; never modify legacy figures."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=P.parent/"results/revision_v5_20261020")
parser.add_argument("--output", type=Path, default=P/"figures/revision_preview_20261020")
args = parser.parse_args()
R, O = args.results, args.output
dependencies = []

def read_json(path):
    dependencies.append(path)
    return json.loads(path.read_text())

complete = read_json(R/"COMPLETE.json")
assert complete["all_converged"] is True
assert complete["timing_solves"] == 72
protocol = read_json(R/"frozen_protocol.json")
assert protocol["matched_scale"] is True and protocol["primary_eta"] == .01
objects = protocol["test"]
assert len(objects) == 8
eta_data = read_json(R/"frozen_eta.json")
old = read_json(P.parent/"results/extension_final_v4/analysis/summary.json")
timing_file = R/"timing/metrics.csv"
dependencies.append(timing_file)
timing = list(csv.DictReader(timing_file.open()))
assert len(timing) == 72
assert all(r["converged"].lower() == "true" for r in timing)
methods, names = ["l2", "l1", "huber"], ["L2", "L1", "Huber"]
colors = dict(zip(methods, ["#4477AA", "#EE7733", "#228833"]))
plt.rcParams.update({"font.size":8, "axes.labelsize":8, "axes.titlesize":8.5,
                     "legend.fontsize":7, "xtick.labelsize":7, "ytick.labelsize":7,
                     "pdf.fonttype":42, "ps.fonttype":42,
                     "axes.spines.top":False, "axes.spines.right":False})
fig, axes = plt.subplots(2, 2, figsize=(7, 3.7), layout="constrained")

ax = axes[0, 0]
for method, name, marker, line in zip(methods, names, ["o","s","^"], ["-","--",":"]):
    d = sorted((x for x in old["few_lights"] if x["method"] == method), key=lambda x:x["lights"])
    x, y = [v["lights"] for v in d], [v["macro_mae"] for v in d]
    ax.plot(x, y, label=name, color=colors[method], marker=marker, ms=3,
            linestyle=line, lw=1.1, markerfacecolor="white" if method=="l1" else colors[method])
    subset = [v for v in d if v["lights"] < 96]
    ax.errorbar([v["lights"] for v in subset], [v["macro_mae"] for v in subset],
                yerr=[v["std_across_seeds"] for v in subset], fmt="none",
                color=colors[method], capsize=2, lw=.8)
ax.set(title="(a) Available illuminations", xlabel="Number of lights",
       ylabel="Macro MAE (°)", xticks=[12,24,48,96], ylim=(14.8,19.1))
ax.legend(ncol=3, loc="upper right", handlelength=1.3, columnspacing=.6)
ax.grid(alpha=.2)

ax = axes[0, 1]
validation = sorted((float(k), float(v)) for k,v in eta_data["validation_macro_mae"].items())
assert [x[0] for x in validation] == protocol["eta_grid"]
vx, vy = np.array(validation).T
assert np.isfinite(vy).all()
selected = float(eta_data["eta"])
assert selected == vx[np.argmin(vy)]
ax.semilogx(vx, vy, "o-", color=colors["huber"], ms=3, lw=1.1)
selected_y = dict(validation)[selected]
ax.scatter([selected], [selected_y], marker="*", color="black", s=55, zorder=4,
           label=f"Selected η = {selected:g}")
ax.set(title="(b) Expanded validation grid", xlabel="Huber threshold η",
       ylabel="Validation macro MAE (°)")
ax.legend(loc="best", framealpha=.8)
ax.grid(alpha=.2)

ax = axes[1, 0]
trace_summary = {}
for method, name in zip(["l1","huber"], ["L1","Huber"]):
    histories = []
    for obj in objects:
        cert = read_json(R/"diagnostics"/f"{obj}_tol0.0001_{method}_certificate.json")
        assert cert["converged"] is True and cert["matched_scale"] is True
        assert len(cert["chunks"]) == 1
        h = cert["chunks"][0]["history"]
        assert all("phase" not in v for v in h)
        it = np.array([v["iteration"] for v in h])
        gap = np.array([v["max_relative_gap"] for v in h])
        assert (np.diff(it)>0).all() and np.isfinite(gap).all() and (gap>0).all()
        histories.append((it,gap))
    # Common measured 25-iteration grid. After a run stops, retain its measured
    # terminal gap; no unobserved further progress is interpolated or asserted.
    grid = np.arange(25, max(h[0][-1] for h in histories)+1, 25)
    values = np.stack([g[np.minimum(np.searchsorted(it,grid),len(it)-1)] for it,g in histories])
    low, median, high = values.min(0), np.median(values,axis=0), values.max(0)
    ax.plot(grid, median, color=colors[method], lw=1.15, label=name)
    ax.fill_between(grid, low, high, color=colors[method], alpha=.16, linewidth=0)
    trace_summary[method] = {"object_terminal_iterations":[int(h[0][-1]) for h in histories],
                             "terminal_gaps":[float(h[1][-1]) for h in histories]}
ax.axhline(1e-4, color=".35", ls=":", lw=.9)
ax.set(xscale="log", yscale="log", title="(c) Matched-scale gap convergence",
       xlabel="Iterations", ylabel="Maximum pixel gap")
ax.legend(loc="upper right", ncol=2, handlelength=1.3)
ax.grid(alpha=.2)

ax = axes[1, 1]
timing_summary = {}
for j,(method,name) in enumerate(zip(methods,names)):
    medians = []
    for obj in objects:
        rows = [r for r in timing if r["method"]==method and r["object"]==obj]
        assert len(rows)==3 and sorted(int(r["repeat"]) for r in rows)==[0,1,2]
        assert all(float(r["tolerance"])==1e-4 for r in rows)
        if method=="huber":
            assert all(float(r["eta"])==.01 for r in rows)
        medians.append(float(np.median([float(r["seconds"]) for r in rows])))
    assert np.isfinite(medians).all() and min(medians)>0
    mean = float(np.mean(medians))
    ax.scatter(j+np.linspace(-.13,.13,8), medians, s=12, color=colors[method], alpha=.7)
    ax.scatter(j, mean, marker="_", s=160, color="black", lw=1.8, zorder=4)
    ax.annotate(f"{mean:.3f}", (j,mean), xytext=(0,8), textcoords="offset points",
                ha="center", fontsize=7)
    timing_summary[method] = {"object_medians":medians,"mean_object_median":mean}
ax.set(yscale="log", title="(d) Matched-scale 96-light timing",
       ylabel="Solve time (s)", xticks=range(3), xticklabels=names, xlim=(-.45,2.45))
ax.margins(y=.25)
ax.grid(axis="y",alpha=.2)

caption = (
    "Sensitivity and numerical diagnostics. (a) Original fixed-threshold illumination "
    "study: means and sample standard deviations of five seed-level eight-object "
    "macro MAEs; the 96-light reference is deterministic. (b) Equal-object validation "
    "MAE on ball and pot1 over the expanded threshold grid under matched-scale stopping. "
    "(c) Median (line) and full range (shading) across eight objects of the maximum "
    "per-pixel gap on 1,024 uniformly sampled foreground pixels per object, selected "
    "with seed 9602 before inspecting errors. Each run's measured final gap is held "
    "constant after stopping; no subsequent progress is implied. Dotted line: 10^-4. "
    "(d) Each dot is an object's median of three full-object solve times; black marks "
    "and labels are means of those eight medians. Panels (c,d) fix eta=0.01 and compare "
    "L1 with Huber/eta using matched-scale gaps; timing includes preparation, transfers "
    "and certificates, excludes data loading/evaluation, and uses no LP polishing. "
    "Iteration counts in (c) do not measure runtime. Panel (a) retains the original "
    "stopping and few-light hybrid protocol."
)
O.mkdir(parents=True, exist_ok=True)
fig.savefig(O/"revision_diagnostics.pdf")
fig.savefig(O/"revision_diagnostics.png", dpi=300)
(O/"revision_diagnostics_metadata.json").write_text(json.dumps({
    "caption":caption, "figsize_inches":[7,3.7], "selected_eta":selected,
    "validation":validation,"objects":objects,"convergence":trace_summary,
    "timing":timing_summary,"source_sha256":{
        str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in dependencies}
}, indent=2))
(O/"revision_diagnostics_caption.txt").write_text(caption+"\n")
print(json.dumps({"output":str(O), "timing":timing_summary,"selected_eta":selected}, indent=2))
