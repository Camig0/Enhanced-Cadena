"""
Generates the three Experiment 1 figures from the raw per-run JSON sweep output.
 
Input: Row-1-noise-1.json, Row-2-noise-2.json, Row-3-noise-3.json
       Each is {lambda_index: {rep_index: {rep, seed, a_hat, f_hat, f_ci, oracle_queries,
                                            flagged_nonconforming, ci_straddles_tau, ...}}}
 
Output: fig1_flag_rate.png, fig2_raw_strip.png, fig3_banding.png, raw_runs.csv
"""
 
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint
 
TAU = 0.848663
LAMBDAS = [0.05, 0.125, 0.19, 0.25, 0.60, 0.90]
FILES = {
    "FINAL/raw/Row-1-noise-1.json": 0.0,
    "FINAL/raw/Row-2-noise-2.json": 0.00184,
    "FINAL/raw/Row-3-noise-3.json": 0.00464,
}
NOISE_LABELS = {
    0.0: "Noiseless",
    0.00184: r"H2 ($1.84\times10^{-3}$)",
    0.00464: r"Forte ($4.64\times10^{-3}$)",
}
 
# ---- Load and flatten -------------------------------------------------------
def load_runs(files: dict[str, float]) -> pd.DataFrame:
    rows = []
    for fname, p2q in files.items():
        with open(fname) as fh:
            data = json.load(fh)
        for lam_idx, runs in data.items():
            lam = LAMBDAS[int(lam_idx)]
            for run in runs.values():
                rows.append({"p2q": p2q, "lambda": lam, **run})
    return pd.DataFrame(rows)
 
 
df = load_runs(FILES)
df.to_csv("raw_runs.csv", index=False)
 
# ---- Figure 1: flag rate per lambda per noise row, with Wilson CI ----------
fig, ax = plt.subplots(figsize=(7.5, 5))
width = 0.25
x = np.arange(len(LAMBDAS))
for i, p2q in enumerate(sorted(df["p2q"].unique())):
    g = (
        df[df["p2q"] == p2q]
        .groupby("lambda")["flagged_nonconforming"]
        .agg(["sum", "count"])
        .reindex(LAMBDAS)
    )
    rate = g["sum"] / g["count"]
    lo, hi = proportion_confint(g["sum"], g["count"], method="wilson")
    ax.bar(
        x + (i - 1) * width, rate, width,
        yerr=[rate - lo, hi - rate], capsize=3,
        label=NOISE_LABELS[p2q],
    )
ax.set_xticks(x)
ax.set_xticklabels([str(l) for l in LAMBDAS])
ax.set_xlabel("λ")
ax.set_ylabel("Flag rate (fraction flagged non-conforming)")
ax.set_title("Flag rate by λ and noise level (Experiment 1, n=3,240)")
ax.legend()
ax.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig("fig1_flag_rate.png", dpi=200)
plt.close(fig)
 
# ---- Figure 2: raw per-run F_hat strip plot, colored by decision ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
for ax, p2q in zip(axes, sorted(df["p2q"].unique())):
    g = df[df["p2q"] == p2q]
    for j, lam in enumerate(LAMBDAS):
        sub = g[g["lambda"] == lam]
        jitter = (np.random.rand(len(sub)) - 0.5) * 0.6
        colors = np.where(sub["flagged_nonconforming"], "#d62728", "#1f77b4")
        ax.scatter(j + jitter, sub["f_hat"], c=colors, s=6, alpha=0.4, linewidths=0)
    ax.axhline(TAU, color="black", linestyle="--", linewidth=1, label=r"$\tau$")
    ax.set_xticks(range(len(LAMBDAS)))
    ax.set_xticklabels([str(l) for l in LAMBDAS])
    ax.set_title(NOISE_LABELS[p2q])
    ax.set_xlabel("λ")
axes[0].set_ylabel(r"$\hat F$ (point estimate, per run)")
axes[0].legend(loc="lower right")
fig.suptitle(r"Raw per-run $\hat F$ vs λ, red = flagged non-conforming")
fig.tight_layout()
fig.savefig("fig2_raw_strip.png", dpi=200)
plt.close(fig)
 
# ---- Figure 3: F_hat colored by oracle_queries (the banding figure) -------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
qs = sorted(df["oracle_queries"].unique())
cmap = plt.get_cmap("viridis", len(qs))
qcolor = {q: cmap(i) for i, q in enumerate(qs)}
for ax, p2q in zip(axes, sorted(df["p2q"].unique())):
    g = df[df["p2q"] == p2q]
    for j, lam in enumerate(LAMBDAS):
        sub = g[g["lambda"] == lam]
        jitter = (np.random.rand(len(sub)) - 0.5) * 0.6
        c = [qcolor[q] for q in sub["oracle_queries"]]
        ax.scatter(j + jitter, sub["f_hat"], c=c, s=8, alpha=0.6, linewidths=0)
    ax.axhline(TAU, color="red", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(LAMBDAS)))
    ax.set_xticklabels([str(l) for l in LAMBDAS])
    ax.set_title(NOISE_LABELS[p2q])
    ax.set_xlabel("λ")
axes[0].set_ylabel(r"$\hat F$")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min(qs), vmax=max(qs)))
cbar = fig.colorbar(sm, ax=axes, shrink=0.8, pad=0.02)
cbar.set_label("oracle_queries (schedule proxy)")
fig.suptitle(r"$\hat F$ colored by round schedule")
fig.savefig("fig3_banding.png", dpi=200)
plt.close(fig)
 
print("Wrote: fig1_flag_rate.png, fig2_raw_strip.png, fig3_banding.png, raw_runs.csv")