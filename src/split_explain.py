"""Pourquoi le decouplage temporel du SPX argumente 'regimes' contre 'cascade' : visualisation."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(3)

N_HALF = 2048
QS_WL = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])

def leaders_from_series(x, jmax=8):
    n = len(x)
    d = [np.abs(x[1:] - x[:-1])]
    for j in range(1, jmax + 1):
        lag = 2 ** j
        K = n // lag - 1
        idx = np.arange(K) * lag
        d.append(np.abs(x[idx + lag] - x[idx]))
    Lc = [d[0]]
    for j in range(1, jmax + 1):
        prev = Lc[j - 1]
        tp = prev[:-1].reshape(-1, 2) if len(prev) % 2 else prev.reshape(-1, 2)
        m = np.maximum(tp[:, 0], tp[:, 1])
        Lc.append(np.maximum(d[j], m[: len(d[j])]))
    L = []
    for j in range(jmax + 1):
        arr = Lc[j]
        pad = np.concatenate([[-np.inf], arr, [-np.inf]])
        L.append(np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:]))
    return L

def zeta_from_leaders(x, qs, j_lo=1, j_hi=7):
    L = leaders_from_series(x)
    z = {}
    for q in qs:
        logZ, js = [], []
        for j in range(j_lo, j_hi + 1):
            v = L[j] ** q
            if np.all(v > 0):
                logZ.append(np.log2(np.mean(v)))
                js.append(j)
        z[q] = np.polyfit(js, logZ, 1)[0]
    return z

df = pd.read_csv(work / "data/spx_rv5.csv", parse_dates=["date"])
df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
s = df["rv5"].dropna()
s = s[s > 0]
tail = s.tail(2 * N_HALF)
X = np.log(tail.values)
dates = df.loc[tail.index, "date"].values

H1, H2 = X[:N_HALF], X[N_HALF:]
z1 = zeta_from_leaders(H1, QS_WL)
z2 = zeta_from_leaders(H2, QS_WL)
H1_wl, H2_wl = z1[1.0], z2[1.0]
print("moitie 1 : H_WL=%.3f" % H1_wl, {q: round(z1[q],3) for q in QS_WL})
print("moitie 2 : H_WL=%.3f" % H2_wl, {q: round(z2[q],3) for q in QS_WL})

fig = plt.figure(figsize=(14, 7.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(dates[:N_HALF], H1, lw=0.7, color="#b91c1c")
ax1.set_title("Moitié 1 : 2005-2013 (crises de 2008 et 2011 empilées)")
ax1.set_ylabel("log RV")
ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(dates[N_HALF:], H2, lw=0.7, color="#1d4ed8")
ax2.set_title("Moitié 2 : 2013-2022 (un régime calme, un spike court en 2020)")
ax2.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, :])
qplot = np.linspace(0.3, 4.2, 50)
ax.plot(qplot, H1_wl * qplot, "-", color="#b91c1c", lw=1.4, alpha=0.7,
        label=f"Null monofractale calée sur la moitié 1 : ζ = qH, H = {H1_wl:.2f}")
ax.plot(QS_WL, [z1[q] for q in QS_WL], "o", color="#b91c1c", ms=7,
        label="Moitié 1 (2005-2013) : les points décrochent vers le bas à grand q (courbure)")
ax.plot(qplot, H2_wl * qplot, "-", color="#1d4ed8", lw=1.4, alpha=0.7,
        label=f"Null monofractale calée sur la moitié 2 : ζ = qH, H = {H2_wl:.2f}")
ax.plot(QS_WL, [z2[q] for q in QS_WL], "s", color="#1d4ed8", ms=6,
        label="Moitié 2 (2013-2022) : les points restent sur la droite (pas de courbure)")
ax.set_xlabel("q")
ax.set_ylabel("ζ(q)")
ax.set_title("Le même indice, deux moitiés : la courbure s'allume avec les régimes empilés, pas avec le spike")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

fig.suptitle("SPX : pourquoi le découplage temporel pointe vers des régimes plutôt qu'une cascade", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(work / "figures/fig7_split_explain.svg", dpi=140)
plt.close(fig)
print("ok")
