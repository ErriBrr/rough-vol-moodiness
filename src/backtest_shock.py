import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

# --- Données communes SPX + VIX (comme vix_test.py)
df = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
df = df[(df.Symbol == ".SPX") & (df.rv5 > 0) & (df.close_price > 0)].copy()
df["dt"] = pd.to_datetime(df.index, utc=True).tz_localize(None).date
px = df[["dt", "close_price", "rv5"]].set_index("dt")

import re
raw = open(f"{D}/data/vix_fred.csv").read()
recs = re.findall(r"(\d{4}-\d{2}-\d{2}),(\d{1,3}\.\d{1,2})", raw)
vix = pd.DataFrame(recs, columns=["d", "VIX"])
vix["VIX"] = pd.to_numeric(vix.VIX)
vix["dt"] = pd.to_datetime(vix.d).dt.date
vix = vix.set_index("dt")["VIX"]

m = px.join(vix, how="inner").dropna()
r = np.diff(np.log(m.close_price.values))
vx = m.VIX.values
N = len(m)

# --- Chocs baissiers, fenetres non chevauchantes
TH = -0.025
idx_shock = np.where(r < TH)[0] + 1
sel, last = [], -10**9
for i in idx_shock:
    if i - last >= 60 and i > 5 and i + 65 < N:
        sel.append(i); last = i
print(f"{len(sel)} chocs (r < -2.5%, espacement >= 60 j), {m.index[0]} -> {m.index[-1]}")

def pnl_event(i, k_in, k_out, stop=True):
    """Short vol: entree J+k_in, sortie J+k_out ou au 1er nouveau choc si stop."""
    a = i + k_in
    b = min(i + k_out, N - 1)
    if a >= N - 1: return None
    if stop:
        for j in range(a, b):
            if r[j] < TH:      # r[j] = rendement du jour j+1
                b = j + 1
                break
    return vx[a] - vx[b], b - a

# --- Grille de robustesse (sans stop, sortie fixe)
print("\nGrille entree/sortie (PnL moyen en points VIX par evenement, sans stop) :")
print("       " + "".join(f"sort {o:3d}j  " for o in [20, 30, 60]))
for k in [1, 3, 5, 10]:
    row = f"J+{k:2d}  "
    for o in [20, 30, 60]:
        pnls = [p[0] for p in (pnl_event(i, k, k + o, stop=False) for i in sel) if p]
        row += f"  {np.mean(pnls):+5.2f}   "
    print(row)

# --- Config principale : entree J+5, sortie J+30, stop au nouveau choc
MAIN = [(i, pnl_event(i, 5, 30, stop=False)) for i in sel]
MAIN = [(i, p) for i, p in MAIN if p]
pnls = np.array([p[0] for _, p in MAIN]); holds = np.array([p[1] for _, p in MAIN])
dates_ev = [m.index[i + 5] for i, _ in MAIN]
hit = (pnls > 0).mean()
boot = np.array([np.mean(np.random.choice(pnls, len(pnls))) for _ in range(5000)])
print(f"\nConfig principale (entree J+5, sortie J+30, SANS stop) :")
print(f"  PnL moyen {pnls.mean():+.2f} pts VIX  |  mediane {np.median(pnls):+.2f}  |  hit rate {hit:.0%}")
print(f"  IC95 bootstrap du PnL moyen : [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")
print(f"  meilleur {pnls.max():+.2f}  |  pire {pnls.min():+.2f}  |  duree moyenne {holds.mean():.0f} j")
print(f"  arrets sur nouveau choc : 0 (on tient les seconds chocs)")
# Variante avec stop au nouveau choc (comparaison)
pnls_s = np.array([p[0] for i, p in ((i, pnl_event(i, 5, 30, stop=True)) for i in sel) if p])
boot_s = np.array([np.mean(np.random.choice(pnls_s, len(pnls_s))) for _ in range(5000)])
print(f"Variante avec stop au nouveau choc : PnL moyen {pnls_s.mean():+.2f} (IC95 [{np.percentile(boot_s,2.5):+.2f}, {np.percentile(boot_s,97.5):+.2f}]), hit {(pnls_s>0).mean():.0%}")
print("   -> le stop ferme la position au pire moment (le VIX vient de remonter)")
yr = pd.Series(pnls, index=pd.to_datetime(dates_ev))
print("\nPar annee :")
for y, g in yr.groupby(yr.index.year):
    print(f"  {y}: {len(g)} ev, PnL total {g.sum():+.2f}")

# --- Baseline : short VIX inconditionnel, 25 j, tous les jours (proxy non-tradeable, juste reference)
base = np.array([vx[t] - vx[min(t + 25, N - 1)] for t in range(0, N - 30, 25)])
print(f"\nBaseline short VIX inconditionnel (tous les 25 j) : PnL moyen {base.mean():+.2f}, hit {(base>0).mean():.0%}")

# --- Figure
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
fig.suptitle("Backtest : vendre la vol implicite apres choc baissier (entree J+5, sortie J+30, sans stop)", y=0.99)
ax = axes[0]
cols = ["#27ae60" if p[0] > 0 else "#c0392b" for _, p in MAIN]
ax.bar(range(len(MAIN)), [p[0] for _, p in MAIN], color=cols)
ax.set_xticks(range(len(MAIN)))
ax.set_xticklabels([d.year for d in dates_ev], rotation=45, fontsize=8)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("PnL (points VIX, short 1 unite de vega)")
ax.set_title(f"PnL par evenement (hit {hit:.0%})")
ax = axes[1]
ax.plot(np.cumsum(pnls), marker="o", ms=4, color="#2c3e50")
ax.set_xlabel("evenements (chronologiques)")
ax.set_ylabel("PnL cumule")
ax.set_title(f"Cumule : {pnls.sum():+.1f} pts sur {len(MAIN)} evenements")
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(f"{D}/figures/fig12_backtest.svg", dpi=110)
print("\nfig12_backtest.svg saved")
