import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root
recs = []
for a, b in [(0, 8), (8, 16), (16, 24), (24, 31)]:
    recs += json.load(open(f"{D}/results/split_part_{a}_{b}.json"))
recs = [r for r in recs if r.get("ok")]

stable, varying = [], []
for r in recs:
    p1, p2 = r["h1"]["p"], r["h2"]["p"]
    (stable if (p1 < 0.05 and p2 < 0.05) else varying).append(r)
print(f"stable: {len(stable)}  varying: {len(varying)}")
for r in varying:
    print(f"  {r['sym']}: p1={r['h1']['p']:.3f} p2={r['h2']['p']:.3f}")

fig, ax = plt.subplots(figsize=(8.2, 7))
for r in stable:
    ax.plot(r["h1"]["b_obs"], r["h2"]["b_obs"], "o", color="#7f8c8d", ms=8, alpha=0.75)
for r in varying:
    ax.plot(r["h1"]["b_obs"], r["h2"]["b_obs"], "s", color="#c0392b", ms=9)
    dx = 0.0015
    ax.annotate(r["sym"].lstrip("."), (r["h1"]["b_obs"] - dx, r["h2"]["b_obs"] - 0.0008),
                fontsize=8, color="#c0392b", ha="right")
for r in stable:
    if r["sym"] in (".STOXX50E", ".NSEI", ".IBEX"):
        ax.annotate(r["sym"].lstrip("."), (r["h1"]["b_obs"] - 0.0012, r["h2"]["b_obs"] - 0.001),
                    fontsize=8, color="#555", ha="right")
lims = [-0.043, 0.004]
xx = np.linspace(lims[0], 0.002, 10)
ax.plot(xx, xx, "k--", lw=1, alpha=0.5)
ax.plot([lims[0], lims[0] * 0.18], [lims[0] * 0.18, lims[0] * 0.18], ":", color="#27ae60", lw=1)
ax.plot([lims[0] * 0.18, lims[0] * 0.18], [lims[0], lims[0] * 0.18], ":", color="#27ae60", lw=1)
ax.text(-0.0225, -0.0035, "courbure stable\n(cascade possible)", fontsize=9, color="#27ae60")
ax.text(-0.024, -0.033, "courbure intermittente :\nvient et repart", fontsize=9, color="#c0392b")
ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("b moitie 1 (2005-2013) : courbure zeta(q)")
ax.set_ylabel("b moitie 2 (2013-2022) : courbure zeta(q)")
ax.set_title(f"27 indices : stabilite temporelle de la courbure multifractale\n"
             f"{len(stable)} stables (gris) vs {len(varying)} intermittents (rouge), null fBm propre par moitie")
fig.tight_layout()
fig.savefig(f"{D}/figures/fig13_split_meta.svg", dpi=110)
print("fig13_split_meta.svg saved")
