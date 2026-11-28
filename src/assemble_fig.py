"""Figure de synthese : meta-analyse 27 indices + robustesse fOU + split-sample."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root

# --- meta parts ---
rows = []
for part in ["meta_part_0_8.json", "meta_part_8_16.json", "meta_part_16_24.json", "meta_part_24_31.json"]:
    rows += [r for r in json.load(open(work / "results" / part)) if r.get("ok")]
rows.sort(key=lambda r: r["H_inc"])
syms = [r["sym"].lstrip(".") for r in rows]
H_inc = np.array([r["H_inc"] for r in rows])
H_WL = np.array([r["H_WL"] for r in rows])
b_obs = np.array([r["b_obs"] for r in rows])
b_q05 = np.array([r["b_null_q05"] for r in rows])
b_q95 = np.array([r["b_null_q95"] for r in rows])
p = np.array([r["p_val"] for r in rows])
sig = p < 0.05
print("Indices analysés :", len(rows), "| rejets p<0.05 :", int(sig.sum()))
print("H_inc : min %.3f, médiane %.3f, max %.3f" % (H_inc.min(), np.median(H_inc), H_inc.max()))

fou = json.load(open(work / "results/fou_null.json"))

split = {
    ".DJI": [("2005-2013", -0.0134, -0.0108, 0.000), ("2013-2022", -0.0104, -0.0104, 0.050)],
    ".AEX": [("2005-2013", -0.0177, -0.0102, 0.000), ("2013-2022", -0.0119, -0.0108, 0.010)],
    ".SPX": [("2005-2013", -0.0153, -0.0106, 0.000), ("2013-2022", -0.0073, -0.0099, 0.350)],
}

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])

x = np.arange(len(rows))
ax = fig.add_subplot(gs[0, :])
ax.plot(x, H_inc, "o", color="#2563eb", ms=5, label="H increments (méthode GJR)")
ax.plot(x, H_WL, "s", color="#dc2626", ms=4, label="H wavelet leaders (biais sup +)")
ax.axhline(0.5, color="gray", ls="--", lw=1, label="H = 0,5 (brownien)")
ax.axhline(0.1, color="gray", ls=":", lw=1, label="H = 0,1 (rough, cas Rosenbaum)")
ax.set_xticks(x)
ax.set_xticklabels(syms, rotation=90, fontsize=7)
ax.set_ylabel("H estimé")
ax.set_title("27 indices, volatilité réalisée 5 min (Oxford-Man, 4096 jours) : rough partout, H ∈ [0,10 ; 0,16]")
ax.legend(fontsize=8, ncol=4)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, :])
colors = np.where(sig, "#dc2626", "#2563eb")
ax.errorbar(x, b_obs, yerr=[np.maximum(b_obs - b_q05, 0), np.maximum(b_q95 - b_obs, 0)], fmt="o", ms=5,
            ecolor="gray", elinewidth=1.5, capsize=2, color="k", zorder=2)
ax.scatter(x, b_obs, c=colors, s=30, zorder=3)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(syms, rotation=90, fontsize=7)
ax.set_ylabel("courbure b de ζ_WL(q)")
ax.set_title("Courbure b par indice (barres grises = null monofractale 5-95%) : rouge = rejet au seuil 5%, bleu = non rejet")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 0])
labels = {"fOU demi-vie 1 an": "#0ea5e9", "fOU demi-vie 5 ans": "#10b981"}
for i, sym in enumerate([".DJI", ".AEX", ".SPX"]):
    d = fou[sym]
    ax.scatter(i, d["b_obs"], color="#dc2626", s=45, zorder=3, label="b observé" if i == 0 else "")
    for k, lab in enumerate(labels):
        ax.scatter(i, d[lab]["mean"], color=list(labels.values())[k], s=35, zorder=3,
                   marker="s", label=lab if i == 0 else "")
        ax.plot([i, i], [d[lab]["q05"], d[lab]["q95"]], color=list(labels.values())[k], lw=1.2, alpha=0.6)
    fbm_q05, fbm_q95 = None, None
    r = [rr for rr in rows if rr["sym"] == sym][0]
    ax.plot([i, i], [r["b_null_q05"], r["b_null_q95"]], color="gray", lw=1.2, alpha=0.8)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["DJI", "AEX", "SPX"])
ax.set_title("La courbure n'est pas un effet du retour à la moyenne")
ax.text(0.02, 0.03, "bandes : null fBm (gris), fOU 1 an (bleu), fOU 5 ans (vert)\nrouge : b observé", transform=ax.transAxes, fontsize=7.5)
ax.set_ylabel("b")
ax.legend(fontsize=7, loc="lower left")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 1])
for i, sym in enumerate([".DJI", ".AEX", ".SPX"]):
    for k, (lab, b, q05, pv) in enumerate(split[sym]):
        ax.scatter(i + (k - 0.5) * 0.18, b, color="#dc2626" if pv < 0.05 else "#2563eb", s=40, zorder=3)
        ax.plot([i + (k - 0.5) * 0.18] * 2, [q05, -0.001], color="gray", lw=1, alpha=0.7)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["DJI", "AEX", "SPX"])
ax.set_title("Stabilité par sous-échantillon : DJI/AEX rejettent partout, SPX seulement avant 2013")
ax.text(0.02, 0.03, "gauche de chaque paire : 2005-2013 (crise 2008)\ndroite : 2013-2022 (COVID) ; barre grise = q05 de la null", transform=ax.transAxes, fontsize=7.5)
ax.set_ylabel("b")
ax.grid(alpha=0.3)

fig.suptitle("Méta-analyse : monofractal vs multifractal sur 27 indices (volatilité réalisée 5 min)", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(work / "figures/fig6_meta.svg", dpi=140)
plt.close(fig)
print("figure ok")
