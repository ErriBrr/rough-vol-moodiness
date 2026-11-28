"""
Simulation illustrative : volatilite "rough" (fBm H=0.1, Gatheral-Jaisson-Rosenbaum)
1) Figure "axe X comprime" : log-volatilite simulee a 5 echelles (20 ans, 10 ans, 5 ans, 1 an, 6 mois)
2) Figure spectre : periodogramme log-log du signal rough (loi de puissance ~ f^{-(2H+1)})
   vs un signal avec de vrais cycles (raies spectrales)
3) Verification : exposants de scaling zeta(q) estimes sur la simulation vs qH
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
work.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
H = 0.1
DAYS_PER_YEAR = 252
N_YEARS = 20
N = N_YEARS * DAYS_PER_YEAR  # 5040 jours


def fgn(N, H, rng):
    """Fractional Gaussian noise par embedding circulaire (Davies-Harte)."""
    r = np.zeros(N)
    k = np.arange(N)
    r[0] = 1.0
    r[1:] = 0.5 * ((k[1:] + 1) ** (2 * H) - 2 * k[1:] ** (2 * H) + (k[1:] - 1) ** (2 * H))
    M = int(2 ** np.ceil(np.log2(2 * N - 2)))
    c = np.zeros(M)
    c[:N] = r
    # embedding circulant : c[M-k] = gamma(k) pour k=1..N-1 (zone centrale libre)
    c[M - np.arange(1, N)] = r[1:N]
    lam = np.fft.fft(c).real
    lam = np.maximum(lam, 0)
    W = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
    Z = np.fft.ifft(np.sqrt(lam) * W)[:N]
    return Z.real * np.sqrt(2 * M) / np.sqrt(r[0])  # variance unitaire des increments


# log-volatilite simulee : fBm H=0.1 + niveau moyen
sigma_scale = 0.3  # amplitude typique de la log-vol annuelle
logvol = -1.0 + sigma_scale * np.concatenate([[0.0], np.cumsum(fgn(N, H, rng))])

# ---------- Figure 1 : axe X comprime, 5 echelles ----------
scales = [("20 ans", N_YEARS * DAYS_PER_YEAR),
          ("10 ans", 10 * DAYS_PER_YEAR),
          ("5 ans", 5 * DAYS_PER_YEAR),
          ("1 an", DAYS_PER_YEAR),
          ("6 mois", DAYS_PER_YEAR // 2)]

fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
for ax, (label, nwin) in zip(axes, scales):
    seg = logvol[-nwin:]
    t = np.arange(nwin) / DAYS_PER_YEAR
    ax.plot(t, seg, lw=0.6, color="#2563eb")
    ax.set_title(label, fontsize=11)
    ax.set_xticks([])
    ax.tick_params(labelsize=8)
    ymin, ymax = seg.min(), seg.max()
    pad = 0.1 * (ymax - ymin)
    ax.set_ylim(ymin - pad, ymax + pad)
fig.suptitle("Log-volatilité simulée (fBm, H = 0.1) à 5 échelles : même aspect, aucune échelle caractéristique",
             fontsize=12)
fig.text(0.5, 0.02, "Simulation synthétique, paramètre calé sur les estimations empiriques H ≈ 0.1", ha="center", fontsize=8, color="gray")
fig.tight_layout(rect=[0, 0.05, 1, 0.93])
fig.savefig(work / "figures/fig1_multiscale.svg", dpi=140)
plt.close(fig)

# ---------- Verification : exposants de scaling zeta(q) ----------
qs = [0.5, 1.0, 2.0, 3.0]
taus = np.array([1, 2, 4, 8, 16, 32, 64])
zeta = {}
for q in qs:
    m = np.array([np.mean(np.abs(logvol[d:] - logvol[:-d]) ** q) for d in taus])
    slope = np.polyfit(np.log(taus), np.log(m), 1)[0]
    zeta[q] = slope

H_est = zeta[1.0]
print("zeta(q) estimes :", {q: round(z, 3) for q, z in zeta.items()})
print("qH theorique   :", {q: round(q * H, 3) for q in qs})
print("H estime via zeta(1) =", round(H_est, 3))

# ---------- Figure 2 : analyse spectrale ----------
def periodogram(x):
    x = x - x.mean()
    psd = np.abs(np.fft.rfft(x)) ** 2 / len(x)
    freqs = np.arange(1, len(psd)) / len(x)  # cycles/jour, on exclut DC
    return freqs, psd[1:]


def logbin(freqs, psd, nbins=30):
    edges = np.logspace(np.log10(freqs.min()), np.log10(freqs.max()), nbins + 1)
    centers, med = [], []
    for i in range(nbins):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if m.sum() > 0:
            centers.append(np.sqrt(edges[i] * edges[i + 1]))
            med.append(np.median(psd[m]))
    return np.array(centers), np.array(med)


# PSD rough moyennee sur plusieurs chemins independants (meme nombre de points)
N_SIM = 24
fc_r = None
pc_r = None
for _ in range(N_SIM):
    lv = -1.0 + sigma_scale * np.concatenate([[0.0], np.cumsum(fgn(N, H, rng))])
    f, p = logbin(*periodogram(lv))
    fc_r = f if fc_r is None else fc_r
    pc_r = p if pc_r is None else pc_r + p
pc_r /= N_SIM

# signal comparaison : bruit brownien + vrais cycles, moyenne sur quelques chemins
def sim_cyclic():
    t = np.arange(N)
    brown = np.cumsum(rng.standard_normal(N))
    return 0.3 * brown / brown.std() + 0.5 * np.sin(2 * np.pi * t / 252.0) \
        + 0.35 * np.sin(2 * np.pi * t / 63.0) + 0.25 * np.sin(2 * np.pi * t / 21.0)

fc_c = None
pc_c = None
for _ in range(8):
    f, p = logbin(*periodogram(sim_cyclic()))
    fc_c = f if fc_c is None else fc_c
    pc_c = p if pc_c is None else pc_c + p
pc_c /= 8


# pentes de loi de puissance sur la bande centrale (on exclut les tres basses freq.,
# bombee par la derive finie de l'echantillon, et les 2 dernieres bins de discretisation)
def fit_slope(fc, pc, skip_low=4, skip_high=2):
    y = np.log10(pc)
    sel = np.isfinite(y) & (y > -np.inf)
    sel[:skip_low] = False
    sel[-skip_high:] = False
    return np.polyfit(np.log10(fc[sel]), y[sel], 1)[0]


slope_r = fit_slope(fc_r, pc_r)
slope_c = fit_slope(fc_c, pc_c)
print("pente spectre rough (theorie -(2H+1) = %.1f) : %.2f" % (-(2 * H + 1), slope_r))
print("pente baseline cyclique (brownien, theorie -2) : %.2f" % slope_c)

fig, axes = plt.subplots(2, 1, figsize=(10, 7))
ax = axes[0]
ax.loglog(fc_r, pc_r, "o-", ms=4, lw=1.2, color="#2563eb", label="Volatilité rough (fBm, H=0.1), PSD moyenne sur 24 sim.")
ff = np.logspace(np.log10(fc_r.min()), np.log10(fc_r.max()), 50)
ref = pc_r[4]
ax.loglog(ff, ref * (ff / fc_r[4]) ** slope_r, "--", color="gray",
          label=f"Loi de puissance  f^{slope_r:.2f}   (théorie  f^-(2H+1) = f^-1.2)")
ax.set_title("Periodogramme log-log : le signal rough n'a pas de raies, seulement une loi de puissance")
ax.set_xlabel("Fréquence (cycles/jour)")
ax.set_ylabel("Densité spectrale")
ax.legend(fontsize=9)

ax = axes[1]
ax.loglog(fc_c, pc_c, "s-", ms=4, lw=1.2, color="#dc2626", label="Bruit brownien + vrais cycles (252 j, 63 j, 21 j), PSD moyenne sur 8 sim.")
for period, color in [(252, "#16a34a"), (63, "#d97706"), (21, "#7c3aed")]:
    f0 = 1.0 / period
    ax.axvline(f0, color=color, ls=":", lw=1.2)
    ax.text(f0 * 1.04, ax.get_ylim()[1] * 0.2, f" raie {period} j", fontsize=8, color=color, rotation=90, va="top")
ax.set_title("Un signal réellement cyclique produit des RAIES spectrales (pics aux fréquences des cycles)")
ax.set_xlabel("Fréquence (cycles/jour)")
ax.set_ylabel("Densité spectrale")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(work / "figures/fig2_spectrum.svg", dpi=140)
plt.close(fig)

print("Figures sauvegardees :", [p.name for p in (work / "figures").glob("fig*.svg")])
