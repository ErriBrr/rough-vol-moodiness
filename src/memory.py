import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

df = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
df = df[(df.Symbol == ".SPX") & (df.rv5 > 0) & (df.close_price > 0)].copy()
lp = np.log(df.close_price.values)   # log price
lv = np.log(df.rv5.values)           # log realized variance
N = len(lv)

deltas = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 500])

def variogram(x, d):
    return ((x[d:] - x[:-d]) ** 2).mean()

Vp = np.array([variogram(lp, d) for d in deltas])   # prix
Vv = np.array([variogram(lv, d) for d in deltas])   # vol

def level_acf(x, d):
    a = x[d:] - x[d:].mean(); b = x[:-d] - x[:-d].mean()
    return (a * b).mean() / (a.std() * b.std())

Rp = np.array([level_acf(lp, d) for d in deltas])
Rv = np.array([level_acf(lv, d) for d in deltas])

sp = np.polyfit(np.log(deltas[:7]), np.log(Vp[:7]), 1)[0]
sv = np.polyfit(np.log(deltas[:7]), np.log(Vv[:7]), 1)[0]
print(f"Variogramme prix  (1-21 j)  : pente {sp:.3f}  (marche aleatoire = 1.00)")
print(f"Variogramme vol  (1-21 j)  : pente {sv:.3f}  (2H, H = {sv/2:.3f})")
print(f"Var prix a 500 j : {Vp[-1]:.4f} vs {Vp[0]*500:.4f} si lineaire -> {'lineaire' if abs(Vp[-1]/(Vp[0]*500)-1)<0.4 else 'sous/sur-lineaire'}")
print(f"Var vol a 500 j  : {Vv[-1]:.3f} vs {Vv[0]*500:.3f} si lineaire -> ratio {Vv[-1]/(Vv[0]*500):.2f}")
print("\nACF de niveau :")
for d, p, v in zip(deltas, Rp, Rv):
    print(f"  delta={d:3d} j : prix {p:.4f} | vol {v:+.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
fig.suptitle("Le prix garde, la vol oublie : deux lois de memoire differentes", y=0.99)

ax = axes[0]
ax.plot(deltas, Vp, "o-", color="#2980b9", label="prix (log SPX) : pente ~ 1")
ax.plot(deltas, Vv, "s-", color="#c0392b", label="vol (log rv5) : pente 0,31 puis plie")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("horizon delta (jours)")
ax.set_ylabel("Var[x(t+delta) - x(t)]")
ax.set_title("Variogrammes : memoire lineaire vs memoire pliee")
ax.legend(fontsize=9)

ax = axes[1]
ax.plot(deltas, Rp, "o-", color="#2980b9", label="prix : autocorrelation ~ 1")
ax.plot(deltas, Rv, "s-", color="#c0392b", label="vol : decroissance lente")
ax.set_xscale("log")
ax.set_xlabel("horizon delta (jours)")
ax.set_ylabel("autocorrelation du niveau")
ax.set_title("Le prix n'oublie jamais, la vol oublie lentement")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)

fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(f"{D}/figures/fig10_memory.svg", dpi=110)
print("\nfig10_memory.svg saved")
