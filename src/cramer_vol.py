import os
import re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

# ---------- Cramer calls (Kull dataset, CC-BY-4.0)
CALLS = os.environ.get("CRAMER_CALLS", os.path.join(D, "data/external/cramer_snapshot_full.csv"))
df = pd.read_csv(CALLS,
                 low_memory=False)
calls = df.drop_duplicates("signal_id")[["signal_id", "signal_date", "signal_type",
                                        "confidence_score", "vix_at_signal"]].copy()
calls["d"] = pd.to_datetime(calls.signal_date)
print("appels uniques:", len(calls), calls.d.min().date(), "->", calls.d.max().date())
print(calls.signal_type.value_counts().to_dict())

calls = calls[calls.signal_type == "start_long"].copy()
calls["wk"] = calls.d.dt.to_period("W-SUN").dt.start_time

g = calls.groupby("wk")
dial = pd.DataFrame({
    "n_new": g.size(),
    "conf": g.confidence_score.mean(),
    "n_days": g.d.nunique(),
}).fillna(0)
dial["per_day"] = dial.n_new / dial.n_days.clip(lower=1)

# ---------- VIX (FRED 2000-2024, tous les chunks)
vix = []
for t in "abcdef":
    raw = open(f"{D}/data/vix_{t}.csv").read()
    vix += re.findall(r"(\d{4}-\d{2}-\d{2}),(\d{1,3}\.\d{1,2})", raw)
vix = pd.DataFrame(vix, columns=["d", "VIX"]).drop_duplicates("d")
vix["d"] = pd.to_datetime(vix.d); vix["VIX"] = vix.VIX.astype(float)
vix = vix.sort_values("d").set_index("d")["VIX"]
print("VIX:", vix.index[0].date(), "->", vix.index[-1].date(), len(vix), "jours")

vw = vix.groupby(vix.index.to_period("W-SUN")).agg(["mean", "max"])
vw.index = vw.index.start_time

# ---------- rv5 SPX
om = pd.read_csv(f"{D}/data/oxfordmanrealizedvolatilityindices.csv", index_col=0)
om = om[(om.Symbol == ".SPX") & (om.rv5 > 0)]
rv = np.log(om.rv5)
rv.index = pd.to_datetime(rv.index, utc=True).tz_localize(None)
rw = rv.groupby(rv.index.to_period("W-SUN")).mean()
rw.index = rw.index.start_time

# ---------- merge hebdo
m = dial.join(vw).join(rw.rename("lrv")).dropna(subset=["mean"])
m["dlogvix_fwd4"] = np.log(m["mean"].shift(-4)) - np.log(m["mean"])
m["dlogvix_fwd8"] = np.log(m["mean"].shift(-8)) - np.log(m["mean"])
m["dlogvix_0"] = np.log(m["mean"])
m["dlogrv_fwd4"] = m.lrv.shift(-4) - m.lrv
print("\nsemaines avec VIX:", len(m))

def corr(a, b):
    x, y = a.dropna(), b.loc[a.dropna().index]
    x = (x - x.mean()); y = (y - y.mean())
    return float((x * y).mean() / (x.std() * y.std()))

print("\ncorrelations hebdo (n = %d semaines):" % len(m))
for dial_col in ["n_new", "per_day", "conf"]:
    c0 = corr(m[dial_col], m.dlogvix_0)
    cf4 = corr(m[dial_col], m.dlogvix_fwd4)
    cf8 = corr(m[dial_col], m.dlogvix_fwd8)
    cr = corr(m[dial_col], m.dlogrv_fwd4) if m.lrv.notna().sum() > 50 else float("nan")
    print(f"  {dial_col:8s}: VIX contemporain {c0:+.3f} | dlogVIX +4sem {cf4:+.3f} | +8sem {cf8:+.3f} | dlog rv5 +4sem {cr:+.3f}")

# attention suit la vol ? VIX_t -> volume t+1..t+4
print("\nVIX predit-il le volume d'appels ?")
for h in [1, 2, 4]:
    c = corr(m.dlogvix_0, m.n_new.shift(-h))
    print(f"  dlogVIX -> n_new +{h} sem : {c:+.3f}")

# ---------- Event study : semaines de fort vs faible enthousiasme
q_hi, q_lo = m.per_day.quantile([0.75, 0.25])
hi = m[m.per_day >= q_hi].index
lo = m[m.per_day <= q_lo].index
H = 8
def vix_path(idxs):
    out = []
    for t in idxs:
        base = np.log(m.loc[t, "mean"])
        path = [np.log(m["mean"].iloc[i]) - base if (i := m.index.get_loc(t) + h) < len(m) else np.nan
                for h in range(H + 1)]
        out.append(path)
    return np.nanmean(np.array(out), axis=0)

p_hi, p_lo = vix_path(hi), vix_path(lo)
print("\nEvent study (log VIX relatif a la semaine 0, moyenne) :")
for h in [1, 2, 4, 8]:
    print(f"  +{h} sem : forte activite {p_hi[h]:+.3f} | faible {p_lo[h]:+.3f}")

# figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
fig.suptitle("Le volume d'appels d'achat de Cramer predit-il la volatilite ? (2018-2024)", y=0.99)
ax = axes[0]
ax.plot(m.index, m.per_day.rolling(8).mean(), color="#c0392b", lw=1.2, label="appels d'achat / emission (MA 8 sem)")
ax2 = ax.twinx()
ax2.plot(m.index, m["mean"], color="#2980b9", lw=1.2, alpha=0.8, label="VIX moyen hebdo")
ax.set_ylabel("appels / jour d'emission", color="#c0392b")
ax2.set_ylabel("VIX", color="#2980b9")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
ax.set_title("Les deux series")

ax = axes[1]
hh = np.arange(H + 1)
ax.plot(hh, p_hi, "o-", color="#c0392b", label="forte activite (top quartile)")
ax.plot(hh, p_lo, "s-", color="#2980b9", label="faible activite (bottom quartile)")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("semaines apres"); ax.set_ylabel("log VIX relatif a S0")
ax.set_title("Trajectoire du VIX apres forte vs faible activite")
ax.legend(fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(f"{D}/figures/fig14_cramer.svg", dpi=110)
print("\nfig14_cramer.svg saved")
