import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

# --- Load
df = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
df = df[(df.Symbol == ".SPX") & (df.rv5 > 0) & (df.close_price > 0)].copy()
df["dt"] = pd.to_datetime(df.index, utc=True).tz_localize(None).date
px = df[["dt", "close_price", "rv5"]].set_index("dt")

import re
raw = open(f"{D}/data/vix_fred.csv").read()
recs = re.findall(r"(\d{4}-\d{2}-\d{2}),(\d{1,3}\.\d{1,2})", raw)
vix = pd.DataFrame(recs, columns=["observation_date", "VIXCLS"])
vix["VIXCLS"] = pd.to_numeric(vix.VIXCLS, errors="coerce")
vix = vix.dropna()
vix["observation_date"] = pd.to_datetime(vix.observation_date)
vix["dt"] = vix.observation_date.dt.date
print("VIX: ", len(vix), "jours valides,", vix.dt.iloc[0], "->", vix.dt.iloc[-1])
vix = vix.set_index("dt")["VIXCLS"]

m = px.join(vix, how="inner").dropna()
print("jours communs:", len(m), m.index[0], "->", m.index[-1])

lp = np.log(m.close_price.values)
lv = np.log(m.rv5.values)          # log variance realisee (journaliere)
lx = np.log(m.VIXCLS.values)       # log VIX (vol implicite 30j, en points)
r = np.diff(lp)

deltas = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233])

def variogram(x, d):
    return ((x[d:] - x[:-d]) ** 2).mean()
def level_acf(x, d):
    a = x[d:] - x[d:].mean(); b = x[:-d] - x[:-d].mean()
    return (a * b).mean() / (a.std() * b.std())

Vv = np.array([variogram(lv, d) for d in deltas])
Vx = np.array([variogram(lx, d) for d in deltas])
sv = np.polyfit(np.log(deltas[:6]), np.log(Vv[:6]), 1)[0]
sx = np.polyfit(np.log(deltas[:6]), np.log(Vx[:6]), 1)[0]
print(f"\nH (vol realisee) = {sv/2:.3f}   |   H (VIX) = {sx/2:.3f}")
print("ACF niveau a 233 j : rv5 %.3f | VIX %.3f" % (level_acf(lv, 233), level_acf(lx, 233)))

# --- Decroissance post-choc : jours avec r < -2.5%, fenetres non chevauchantes (>= 60 j)
idx_shock = np.where(r < -0.025)[0] + 1     # index jour du choc dans m (r[i] = jour i+1)
sel, last = [], -10**9
for i in idx_shock:
    if i - last >= 60 and i > 65 and i + 60 < len(m):
        sel.append(i); last = i
print(f"\nchocs r < -2.5% (fenetres >= 60 j) : {len(sel)} evenements")

H_ = 60
def decay_curve(x):
    out = []
    for i in sel:
        base = x[i - 60:i - 4].mean()          # niveau pre-choc
        path = np.array([x[i + h] - base for h in range(0, H_ + 1)])
        out.append(path)
    return np.mean(out, axis=0)

dc_v = decay_curve(lv)   # log variance realisee
dc_x = decay_curve(lx)   # log VIX
print("exces moyen au jour du choc  : rv5 %.3f | VIX %.3f" % (dc_v[0], dc_x[0]))
for h in [1, 5, 10, 20, 40, 60]:
    print(f"  h={h:2d} j : excès restant (base 1.0)  rv5 {dc_v[h]/dc_v[0]:.2f} | VIX {dc_x[h]/dc_x[0]:.2f}")

# demi-vie empirique (retour a 50% de l'exces)
def half_life(dc):
    for h in range(1, H_ + 1):
        if dc[h] < dc[0] / 2:
            return h
    return None
print("demi-vie de l'exces : rv5 %s | VIX %s" % (half_life(dc_v), half_life(dc_x)))

# --- Prime de risque de variance : VIX^2 vs variance realisee 21 j future
rv_fwd = pd.Series(m.rv5.values, index=m.index).rolling(21).sum().shift(-21) * (252 / 21)  # annualisee
vix2 = (m.VIXCLS.values / 100) ** 2
mask = ~rv_fwd.isna().values & (rv_fwd.values > 0)
vrp = vix2[mask] / rv_fwd.values[mask]
print(f"\nVIX^2 / var realisee 21j future : moyenne {vrp.mean():.2f} | mediane {np.median(vrp):.2f} | part de jours VRP>1 : {(vrp>1).mean():.0%}")

# --- Figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
fig.suptitle("Oubli implicite (VIX) vs oubli realise (rv5), SPX 2000-2022", y=0.99)

ax = axes[0]
ax.plot(deltas, Vv, "s-", color="#c0392b", label=f"vol realisee : pente 2H = {sv:.2f} (H = {sv/2:.2f})")
ax.plot(deltas, Vx, "o-", color="#2980b9", label=f"VIX : pente 2H = {sx:.2f} (H = {sx/2:.2f})")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("horizon delta (jours)"); ax.set_ylabel("Var[log vol]")
ax.set_title("Deux lois de rugosite")
ax.legend(fontsize=8)

ax = axes[1]
hh = np.arange(0, H_ + 1)
ax.plot(hh, dc_v / dc_v[0], "s-", color="#c0392b", label="vol realisee")
ax.plot(hh, dc_x / dc_x[0], "o-", color="#2980b9", label="VIX (implicite)")
ax.axhline(0.5, color="gray", ls=":", lw=1)
ax.set_xlabel("jours apres le choc (r < -2.5%)")
ax.set_ylabel("exces restant (base 1.0)")
ax.set_title(f"Oubli apres choc ({len(sel)} evenements)")
ax.legend(fontsize=9)

fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(f"{D}/figures/fig11_vix.svg", dpi=110)
print("\nfig11_vix.svg saved")
