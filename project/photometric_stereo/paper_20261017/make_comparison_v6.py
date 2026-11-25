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
parser.add_argument("--output", type=Path, default=P/"figures/revision_v6_20261020")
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

controlled_path = P.parent/"results/revision_v6_bundle_20261020/revision_v6_controlled_lp_20261020/summary.json"
controlled = read_json(controlled_path)
assert read_json(controlled_path.parent/"COMPLETE.json")["solves"] == 280
arms = ["l2","l1","huber_001","huber_01"]
armnames = ["L2","L1","Huber .01","Huber .1"]
armcolors = ["#4477AA","#EE7733","#228833","#AA3377"]
for ax, kind, panel in zip(axes[1], ["positive","symmetric"], ["c","d"]):
    for arm,name,color,marker,line in zip(arms,armnames,armcolors,["o","s","^","D"],["-","--",":","-."]):
        rows=sorted([r for r in controlled if r["sigma"]==.03 and r["arm"]==arm and r["corruption"] in ["none",kind]],key=lambda r:r["fraction"])
        assert len(rows)==4 and all(r["seeds"]==5 for r in rows)
        ax.errorbar([r["fraction"]*100 for r in rows],[r["mae_mean"] for r in rows],yerr=[r["mae_seed_sd"] for r in rows],color=color,marker=marker,ls=line,ms=3,lw=1,label=name,capsize=2)
    ax.set(title=f"({panel}) {kind.capitalize()} additive outliers",xlabel="Contamination probability (%)",ylabel="MAE (°)",xticks=[0,10,20,30])
    ax.legend(ncol=2,fontsize=6.5,handlelength=1.4,columnspacing=.7)
    ax.grid(alpha=.2)
O.mkdir(parents=True,exist_ok=True)
fig.savefig(O/"comparison_v6.pdf")
fig.savefig(O/"comparison_v6.png",dpi=300)
(O/"comparison_v6_metadata.json").write_text(json.dumps({"controlled_sigma":.03,"seeds":5,"fixed_huber_thresholds":[.01,.1],"primary_threshold":.01,"source_sha256":{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in dependencies}},indent=2))
