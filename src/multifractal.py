"""
Monofractal (fBm H=0.1, cas Rosenbaum) vs multifractal (cascade multiplicative,
type Mandelbrot 1974 / Calvet-Fisher) :
  - estimation des exposants de scaling zeta(q) par structure functions
  - spectre de singularites D(h) via transformee de Legendre
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(2024)

H = 0.1
P = 0.75            # multiplicateur fort de la cascade binomiale
J = 13
N = 2 ** J          # 8192 pas (~32 ans en journalier)
N_SIM = 16
TAUS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
FIT_TAUS = TAUS[(TAUS >= 4) & (TAUS <= 128)]
QS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])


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


def cascade(j, p, rng):
    """Cascade binomiale conservative : c_i > 0, E[c_i] = 1."""
    c = np.ones(1)
    for _ in range(j):
        m = np.where(rng.random(len(c)) < 0.5, p, 1 - p)
        c = np.stack([c * m, c * (1 - m)], axis=1).ravel()
    return c


def structure_functions(path, taus, qs):
    return np.array([[np.mean(np.abs(path[t:] - path[:-t]) ** q) for t in taus] for q in qs])


# --- accumulation sur N_SIM realisations ---
Sq_mono = np.zeros((len(QS), len(TAUS)))
Sq_multi = np.zeros((len(QS), len(TAUS)))
for _ in range(N_SIM):
    mono = np.concatenate([[0.0], np.cumsum(fgn(N, H, rng))]) * 0.3 - 1.0
    Sq_mono += structure_functions(mono, TAUS, QS)
    incr = np.sqrt(cascade(J, P, rng)) * rng.standard_normal(N)
    multi = np.concatenate([[0.0], np.cumsum(incr)])
    Sq_multi += structure_functions(multi, TAUS, QS)
Sq_mono /= N_SIM
Sq_multi /= N_SIM

mask_fit = np.isin(TAUS, FIT_TAUS)
zeta_mono = np.array([np.polyfit(np.log(FIT_TAUS), np.log(Sq_mono[i][mask_fit]), 1)[0]
                      for i in range(len(QS))])
zeta_multi = np.array([np.polyfit(np.log(FIT_TAUS), np.log(Sq_multi[i][mask_fit]), 1)[0]
                       for i in range(len(QS))])

print("q          :", QS)
print("zeta mono  :", np.round(zeta_mono, 3), " (theorie qH =", np.round(QS * H, 3), ")")
print("zeta multi :", np.round(zeta_multi, 3))
zeta_multi_th = 1 - np.log2(P ** (QS / 2) + (1 - P) ** (QS / 2))
print("theorie multi:", np.round(zeta_multi_th, 3))

# ajustements parametriques : droite (mono) vs quadratique concave (multi)
H_fit = np.sum(QS * zeta_mono) / np.sum(QS ** 2)              # zeta = H*q
A = np.stack([QS, QS ** 2], axis=1)
a_casc, b_casc = np.linalg.lstsq(A, zeta_multi, rcond=None)[0]  # zeta = a q + b q^2
print(f"H mono estime = {H_fit:.3f} ;  multi: zeta(q) = {a_casc:.3f} q {b_casc:+.3f} q^2")

# --- spectre de singularites D(h) ---
# theorie cascade : zeta(q) = 1 - log2(p^{q/2} + (1-p)^{q/2})
def zeta_multi_th_fun(q):
    return 1 - np.log2(P ** (q / 2) + (1 - P) ** (q / 2))

q_grid = np.linspace(-8, 8, 1601)
z_grid = zeta_multi_th_fun(q_grid)
h_grid = np.gradient(z_grid, q_grid)
D_grid = 1 + q_grid * h_grid - z_grid
keep = np.isfinite(D_grid) & (D_grid >= 0) & (h_grid > 0.05) & (h_grid < 1.6)

# empirical (Legendre sur les fits) : mono -> point ; multi -> parabole
H_emp = zeta_mono[1]  # zeta(1) = H
q_par = np.linspace(-5.3, 5.3, 301)
h_par = a_casc + 2 * b_casc * q_par
D_par = 1 + b_casc * q_par ** 2

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(QS, QS * H, "-", color="gray", lw=1.5, label=f"Monofractal théorie : ζ(q) = qH, H = {H}")
ax.plot(QS, zeta_mono, "o", color="#2563eb", ms=6, label="Monofractal simulé (fBm, cas Rosenbaum)")
ax.plot(QS, zeta_multi_th_fun(QS), "-", color="#991b1b", lw=1.5,
        label="Multifractal théorie : ζ(q) concave (cascade)")
ax.plot(QS, zeta_multi, "s", color="#dc2626", ms=6, label="Multifractal simulé (cascade binomiale)")
ax.set_xlabel("q  (ordre du moment)")
ax.set_ylabel("ζ(q)")
ax.set_title("Exposants de scaling : droite (monofractal) vs concave (multifractal)")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot([H, H], [0, 1], "-", color="#2563eb", lw=2.5)
ax.plot([H], [1], "o", color="#2563eb", ms=8)
ax.annotate(f"monofractal :\nun seul exposant h = {H}", xy=(H, 1), xytext=(H + 0.13, 0.78),
            fontsize=9, color="#2563eb",
            arrowprops=dict(arrowstyle="->", color="#2563eb"))
ax.plot(h_grid[keep], D_grid[keep], "-", color="#991b1b", lw=1.8,
        label="Multifractal théorie (Legendre)")
ax.plot(h_par, D_par, "--", color="#dc2626", lw=1.3,
        label=f"Estimé sur la simulation : ζ(q) ≈ {a_casc:.2f}q {b_casc:+.2f}q²")
ax.set_xlabel("h  (exposant de Hölder local)")
ax.set_ylabel("D(h)")
ax.set_title("Spectre de singularités : pic unique vs cloche")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_xlim(-0.05, 1.15)
ax.set_ylim(-0.05, 1.15)

fig.suptitle("Le test monofractal / multifractal : ζ(q) et son dual D(h)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(work / "figures/fig3_multifractal.svg", dpi=140)
plt.close(fig)
print("figure ok")
