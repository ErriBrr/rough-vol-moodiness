import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

df = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
df = df[(df.Symbol == ".SPX") & (df.rv5 > 0)].copy()
lv = np.log(df.rv5.values)                # log realized variance, 5552 days
N = len(lv)
dlv = np.diff(lv)

# --- 1) ACF of daily increments: anti-persistence (H < 1/2)
def acf(x, k):
    x = x - x.mean()
    return (x[:-k] * x[k:]).mean() / x.var()
acfs = {k: acf(dlv, k) for k in range(1, 11)}
ci = 1.96 / np.sqrt(N)
print("ACF des increments dlog vol (lags 1-10):")
for k, v in acfs.items():
    print(f"  lag {k:2d}: {v:+.3f}")

# --- 2) Variogram: V(delta) = E[(lv_{t+delta} - lv_t)^2]
deltas = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 500])
V = []
for d in deltas:
    V.append(((lv[d:] - lv[:-d]) ** 2).mean())
V = np.array(V)
# slope 2H on short lags (1-21), long-lag behaviour
sl = np.polyfit(np.log(deltas[:7]), np.log(V[:7]), 1)[0]
sll = np.polyfit(np.log(deltas[8:]), np.log(V[8:]), 1)[0]
print(f"\nVariogram: pente log-log petits deltas (1-21j) = {sl:.3f}  ->  2H ~ {sl:.2f}, H ~ {sl/2:.3f}")
print(f"          pente grands deltas (144-500j) = {sll:.3f}  (fBm: resterait a {sl:.2f})")
for d, v in zip(deltas, V):
    print(f"  delta={d:3d}j: V={v:.3f}  (racine = {np.sqrt(v):.2f} en log-var)")

# --- Figure
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fig.suptitle("Pourquoi la volatilite n'explose pas : anti-persistence + retour a la moyenne", y=0.99)

ax = axes[0]
ax.plot(deltas, V, "o-", color="#2c3e50", label="SPX (rv5, 2000-2022)")
xx = np.linspace(deltas[0], deltas[-1], 50)
ax.plot(xx, V[0] * xx ** sl, "--", color="#c0392b",
        label=f"fBm pur : pente 2H = {sl:.2f} continue")
ax.annotate("pente observee :\n0,31 (1-21 j) puis 0,20 (144-500 j)",
            xy=(500, V[-1]), xytext=(60, 3.1), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(0.3, 6)
ax.set_xlabel("horizon delta (jours)"); ax.set_ylabel("Var[log vol(t+delta) - log vol(t)]")
ax.set_title("Variogramme : la fuite ralentit (sous la fBm)")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
ks = list(acfs.keys()); vs = [acfs[k] for k in ks]
ax.bar(ks, vs, color=["#c0392b" if v < 0 else "#7f8c8d" for v in vs])
ax.axhline(0, color="k", lw=0.8)
ax.axhline(ci, color="#2980b9", ls="--", lw=1); ax.axhline(-ci, color="#2980b9", ls="--", lw=1)
ax.set_xlabel("decalage (jours)"); ax.set_ylabel("autocorrelation de dlog vol")
ax.set_title("Increments anti-persistants (H < 1/2)")
ax.set_xticks(ks)

fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(f"{D}/figures/fig9_stabilisation.svg", dpi=110)
print("\nfig9_stabilisation.svg saved")
