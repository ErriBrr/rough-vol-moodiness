import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

# --- Load SPX: close prices + rv5 from the Oxford-Man file
df = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
df = df[df.Symbol == ".SPX"].copy()
df["dt"] = pd.to_datetime(df.index, utc=True).tz_localize(None).date
df = df[["dt", "close_price", "rv5"]].dropna()
df = df[(df.close_price > 0) & (df.rv5 > 0)].reset_index(drop=True)
print("N days:", len(df), df.dt.iloc[0], "->", df.dt.iloc[-1])

# Day i has close[i] and rv5[i]. Same-day pair: return r_i = log(close[i]/close[i-1]),
# vol change dlv_i = log(rv5[i]) - log(rv5[i-1]), for i = 1..N-1.
r0   = np.diff(np.log(df.close_price.values))   # r_1..r_{N-1}
dlv0 = np.diff(np.log(df.rv5.values))           # dlv_1..dlv_{N-1}
N = len(r0)

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return (a * b).mean() / (a.std() * b.std())

# --- 1) Lead-lag cross-correlation: corr(r_t, dlog sigma_{t+k}), k=-10..10
lags = np.arange(-10, 11)
cc = []
for k in lags:
    if k >= 0:
        cc.append(corr(r0[:N - k], dlv0[k:]))
    else:
        cc.append(corr(r0[-k:], dlv0[:N + k]))
cc = np.array(cc)
ci = 1.96 / np.sqrt(N)
print("\nCross-corr r_t vs dlog(sigma)_{t+k}:")
for k, c in zip(lags, cc):
    print(f"  k={k:+d}: {c:+.3f}")

# --- 2) Asymmetric response: dlog sigma_t = a + bpos*r_t*1{r>0} + bneg*r_t*1{r<0}
X = np.column_stack([np.ones(N), r0 * (r0 > 0), r0 * (r0 < 0)])
coef, *_ = np.linalg.lstsq(X, dlv0, rcond=None)
resid = dlv0 - X @ coef
se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * resid.var(ddof=3))
print(f"\nAsym response: b+ = {coef[1]:+.3f} (se {se[1]:.3f})   b- = {coef[2]:+.3f} (se {se[2]:.3f})")

# --- 3) Rolling 1-year correlation corr(r, dlog sigma)
w = 252
dates = pd.to_datetime(df.dt.iloc[1:])
roll = pd.Series(index=dates, dtype=float)
for i in range(w, N):
    roll.iloc[i] = corr(r0[i - w:i], dlv0[i - w:i])
roll = roll.dropna()

# regimes: split at 2013 (same boundary as the split-sample study, ~2048d from Nov 2005)
m1 = roll[roll.index < pd.Timestamp("2013-06-01")]
m2 = roll[roll.index >= pd.Timestamp("2013-06-01")]
print(f"\nRolling 1y corr: mean {roll.mean():+.3f}  |  <2013: {m1.mean():+.3f}  |  >=2013: {m2.mean():+.3f}")
print(f"share of days with corr < -0.2: pre-2013 {(m1 < -0.2).mean():.0%}  post-2013 {(m2 < -0.2).mean():.0%}")

# --- Figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
fig.suptitle("Effet de levier sur le SPX : comment l'identifier", y=0.99)

ax = axes[0]
ax.bar(lags, cc, color=["#c0392b" if c < 0 else "#7f8c8d" for c in cc])
ax.axhline(0, color="k", lw=0.8)
ax.axhline(ci, color="#2980b9", ls="--", lw=1); ax.axhline(-ci, color="#2980b9", ls="--", lw=1)
ax.set_xlabel("décalage k (jours)")
ax.set_ylabel("corr(r_t, dlog vol_{t+k})")
ax.set_title(f"Corrélogramme lead-lag (N={N})")

ax = axes[1]
ax.bar([0, 1], [coef[1], coef[2]], yerr=1.96 * se[[1, 2]], color=["#27ae60", "#c0392b"], width=0.5, capsize=4)
ax.set_xticks([0, 1]); ax.set_xticklabels(["hausses r>0", "baisses r<0"])
ax.set_ylabel("réponse de dlog vol à r_t")
ax.set_title("Réponse asymétrique (b+/b-)")

ax = axes[2]
roll.plot(ax=ax, color="#2c3e50", lw=1)
ax.axhline(0, color="k", lw=0.8)
ax.axvspan(roll.index[0], pd.Timestamp("2013-06-01"), color="#c0392b", alpha=0.08)
ax.text(pd.Timestamp("2008-01-01"), roll.max() * 0.92, "régimes empilés\n2005-2013", fontsize=8, color="#c0392b")
ax.text(pd.Timestamp("2016-06-01"), roll.max() * 0.92, "2013-2022", fontsize=8, color="#2980b9")
ax.set_ylabel("corr glissante 252 j")
ax.set_title("L'effet de levier varie dans le temps")

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{D}/figures/fig8_leverage.svg", dpi=110)
print("\nfig8_leverage.svg saved")
