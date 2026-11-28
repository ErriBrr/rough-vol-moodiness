"""
Analyse multifractale REELLE : log-volatilite realisee du S&P 500 (rv5 Oxford-Man, 2005-2022)
1) Replication GJR : zeta(q) par structure functions (increments)
2) Wavelet leaders (Haar) : zeta(q), D(h) (Legendre)
3) Test null monofractale par bootstrap parametrique (fBm, H appari) + controle cascade
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(2026)

# ---------------- donnees ----------------
df = pd.read_csv(work / "data/spx_rv5.csv", parse_dates=["date"])
N_USE = 4096
tail = df.tail(N_USE).reset_index(drop=True)
X = np.log(tail["rv5"].values)
dates = pd.to_datetime(tail["date"], utc=True).dt.tz_localize(None).values
print("Serie : N = %d jours, de %s a %s" % (len(X), str(tail["date"].iloc[0])[:10], str(tail["date"].iloc[-1])[:10]))

# ---------------- ondelettes de Haar + leaders ----------------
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
        logZ = []
        js = []
        for j in range(j_lo, j_hi + 1):
            v = L[j] ** q
            if np.all(v > 0):
                logZ.append(np.log2(np.mean(v)))
                js.append(j)
        z[q] = np.polyfit(js, logZ, 1)[0]
    return z

def zeta_increments(x, qs, taus):
    out = {}
    for q in qs:
        m = [np.mean(np.abs(x[t:] - x[:-t]) ** q) for t in taus]
        out[q] = np.polyfit(np.log2(taus), np.log2(m), 1)[0]
    return out

# ---------------- generateurs ----------------
def fgn(n, H, rng):
    r = np.zeros(n)
    k = np.arange(n)
    r[0] = 1.0
    r[1:] = 0.5 * ((k[1:] + 1) ** (2 * H) - 2 * k[1:] ** (2 * H) + (k[1:] - 1) ** (2 * H))
    M = int(2 ** np.ceil(np.log2(2 * n - 2)))
    c = np.zeros(M)
    c[:n] = r
    c[M - np.arange(1, n)] = r[1:n]
    lam = np.maximum(np.fft.fft(c).real, 0)
    W = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
    Z = np.fft.ifft(np.sqrt(lam) * W)[:n]
    return Z.real * np.sqrt(2 * M)

def fbm(n, H, rng):
    return np.concatenate([[0.0], np.cumsum(fgn(n - 1, H, rng))])

def cascade_path(n, p, rng):
    j = int(np.ceil(np.log2(n)))
    c = np.ones(1)
    for _ in range(j):
        m = np.where(rng.random(len(c)) < 0.5, p, 1 - p)
        c = np.stack([c * m, c * (1 - m)], axis=1).ravel()
    incr = np.sqrt(c[:n]) * rng.standard_normal(n)
    return np.concatenate([[0.0], np.cumsum(incr[:-1])])

QS_WL = np.array([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
QS_INC = np.array([0.5, 1.0, 2.0, 3.0])
TAUS_INC = np.array([1, 2, 4, 8, 16, 32, 64, 128])
QS_FIT = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
A_FIT = np.stack([QS_FIT, QS_FIT ** 2], axis=1)

# ---------------- 1) donnees reelles ----------------
z_inc = zeta_increments(X, QS_INC, TAUS_INC)
z_WL = zeta_from_leaders(X, QS_WL)
H_inc = z_inc[1.0]
H_WL = z_WL[1.0]
z_fit = np.array([z_WL[q] for q in QS_FIT])
a_obs, b_obs = np.linalg.lstsq(A_FIT, z_fit, rcond=None)[0]
print("zeta increments (GJR) :", {q: round(v, 3) for q, v in z_inc.items()}, " -> H_inc =", round(H_inc, 3))
print("zeta wavelet leaders  :", {q: round(v, 3) for q, v in z_WL.items()}, " -> H_WL =", round(H_WL, 3))
print(f"courbure observee b = {b_obs:.4f}  (zeta_WL(q) = {a_obs:.3f}q {b_obs:+.4f}q^2)")

# ---------------- 2) null monofractale : bootstrap fBm ----------------
N_BOOT = 200
b_null, H_null, Dh_null, h_null_all = [], [], [], []
for _ in range(N_BOOT):
    z_sim = zeta_from_leaders(fbm(N_USE, H_WL, rng), QS_WL)
    zf = np.array([z_sim[q] for q in QS_FIT])
    b_null.append(np.linalg.lstsq(A_FIT, zf, rcond=None)[0][1])
    H_null.append(z_sim[1.0])
    zz = np.array([z_sim[q] for q in QS_WL])
    hh = np.gradient(zz, QS_WL)
    Dh_null.append(1 + QS_WL * hh - zz)
    h_null_all.append(hh)
b_null = np.array(b_null)
p_val = np.mean(b_null <= b_obs)
print(f"null fBm(H={H_WL:.2f}) : b mean={b_null.mean():.4f}, q5={np.quantile(b_null,0.05):.4f}, q95={np.quantile(b_null,0.95):.4f} ; p-value obs = {p_val:.3f}")
print(f"biais sup leaders sur null : H_null mean = {np.mean(H_null):.3f} (H simule {H_WL:.2f})")

# null secondaire : pente des leaders sous fBm(H_inc) pour comparer a 0.24
H_le_null = [zeta_from_leaders(fbm(N_USE, H_inc, rng), np.array([1.0]))[1.0] for _ in range(60)]
H_le_null = np.array(H_le_null)
z_le = (H_WL - H_le_null.mean()) / H_le_null.std()
print(f"null fBm(H={H_inc:.3f}) : pente leaders mean={H_le_null.mean():.3f} sd={H_le_null.std():.3f} ; obs {H_WL:.3f} -> z = {z_le:.1f}")

# ---------------- 3) controle positif : cascade multifractale ----------------
N_CTRL = 30
b_ctrl, z_ctrl_all = [], []
for _ in range(N_CTRL):
    z_sim = zeta_from_leaders(cascade_path(N_USE, 0.75, rng), QS_WL)
    zf = np.array([z_sim[q] for q in QS_FIT])
    b_ctrl.append(np.linalg.lstsq(A_FIT, zf, rcond=None)[0][1])
    z_ctrl_all.append([z_sim[q] for q in QS_WL])
b_ctrl = np.array(b_ctrl)
z_ctrl_all = np.array(z_ctrl_all)
p_ctrl = np.mean(b_ctrl <= b_obs)
print(f"controle cascade : b mean={b_ctrl.mean():.4f} (q5={np.quantile(b_ctrl,0.05):.4f}) ; tous < b_obs ? p = {p_ctrl:.3f}")

# ---------------- 4) D(h) ----------------
h_data = np.gradient(np.array([z_WL[q] for q in QS_WL]), QS_WL)
D_data = 1 + QS_WL * h_data - np.array([z_WL[q] for q in QS_WL])
z_ctrl_m = z_ctrl_all.mean(axis=0)
h_ctrl = np.gradient(z_ctrl_m, QS_WL)
D_ctrl = 1 + QS_WL * h_ctrl - z_ctrl_m

# ---------------- figure ----------------
fig = plt.figure(figsize=(14, 8.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35])

ax = fig.add_subplot(gs[0, :])
ax.plot(dates, X, lw=0.7, color="#1e3a8a")
ax.set_title("Log-volatilité réalisée du S&P 500 (variance réalisée 5 min, Oxford-Man ; 4096 jours, nov. 2005 - févr. 2022)")
ax.set_ylabel("log RV")
for d, lab in [("2008-10-15", "2008"), ("2020-03-16", "COVID"), ("2011-08-08", "2011")]:
    d = np.datetime64(d)
    if dates.min() < d < dates.max():
        ax.axvline(d, color="red", ls=":", lw=0.8, alpha=0.7)
        ax.text(d, ax.get_ylim()[1] * 0.98, " " + lab, color="red", fontsize=8, va="top")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 0])
qplot = np.linspace(-1, 4, 60)
ax.plot(qplot, H_inc * qplot, "-", color="#2563eb", lw=1.6,
        label=f"ζ = qH, H = {H_inc:.3f} (méthode GJR : increments)")
ax.plot(QS_INC, [z_inc[q] for q in QS_INC], "o", color="#2563eb", ms=7,
        label="ζ(q) increments, données réelles (réplication GJR)")
ax.plot(qplot, a_obs * qplot + b_obs * qplot ** 2, "--", color="#dc2626", lw=1.3,
        label=f"Leaders Haar : {a_obs:.3f}q {b_obs:+.4f}q², p = {p_val:.2f}")
ax.plot(QS_FIT, z_fit, "s", color="#dc2626", ms=6, label="ζ(q) wavelet leaders, données réelles")
ax.fill_between(qplot, (a_obs + np.quantile(b_null, 0.05)) * qplot + np.quantile(b_null, 0.05) * qplot ** 2,
               (a_obs + np.quantile(b_null, 0.95)) * qplot + np.quantile(b_null, 0.95) * qplot ** 2,
               color="gray", alpha=0.18, label="Null monofractale : bande 5-95% de la courbure (200 fBm)")
ax.set_xlabel("q")
ax.set_ylabel("ζ(q)")
ax.set_title("Exposants de scaling sur données réelles S&P 500")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 1])
Dh_null = np.array(Dh_null)
h_null_all = np.array(h_null_all)
for i in range(0, N_BOOT, 4):
    hh = h_null_all[i]
    seln = hh > -0.2
    ax.plot(hh[seln], np.clip(Dh_null[i], -0.05, 1.05)[seln], color="gray", alpha=0.10, lw=0.6)
pos = h_data > -0.2
ax.plot(h_data[pos], np.clip(D_data, -0.05, 1.05)[pos], "o-", color="#dc2626", ms=6,
        label="D(h) données S&P (Legendre de ζ_WL)")
posc = (h_ctrl > -0.2) & (D_ctrl > -0.05)
ax.plot(h_ctrl[posc], D_ctrl[posc], "--", color="#f59e0b", lw=1.5,
        label="Contrôle multifractal (cascade) : ce que le test détecterait")
ax.axvline(H_WL, color="#2563eb", ls=":", lw=1.6,
           label=f"Null monofractale : pic en h = {H_WL:.2f} (échelle leaders)")
ax.set_xlabel("h (exposant de Hölder local)")
ax.set_ylabel("D(h)")
ax.set_title("Spectre de singularités vs null monofractale (200 bootstraps fBm)")
ax.set_xlim(-0.25, 0.9)
ax.set_ylim(-0.08, 1.15)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("Volatilité réalisée du S&P 500 (5 min, 2005-2022) : test monofractal vs multifractal par wavelet leaders", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(work / "figures/fig4_real_spx.svg", dpi=140)
plt.close(fig)

# table
print("\nTABLE (q, zeta_inc, q*H_inc, zeta_WL):")
for q in [0.5, 1.0, 2.0, 3.0]:
    print(f"{q} | {z_inc[q]:.3f} | {q*H_inc:.3f} | {z_WL[q]:.3f}")
print("D(h) data:", [(round(float(h), 3), round(float(D), 3)) for h, D in zip(h_data, D_data) if D > -0.05])
