"""Illustration de 'rugueux' : meme amplitude, textures differentes (fBm H = 0.05 -> 0.9)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(5)
N = 1024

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

Hs = [0.05, 0.1, 0.5, 0.9]
labels = ["H = 0,05\n(encore plus rugueux que la vol observée)",
          "H = 0,1\n(volatilité réalisée, cas Rosenbaum)",
          "H = 0,5\n(mouvement brownien)",
          "H = 0,9\n(quasi lisse, persistent)"]

fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for ax, H, lab in zip(axes, Hs, labels):
    path = np.concatenate([[0.0], np.cumsum(fgn(N, H, rng))])
    path = (path - path.mean()) / path.std()   # meme amplitude totale pour tous
    ax.plot(path, lw=0.7, color="#2563eb")
    ax.set_title(lab, fontsize=10)
    ax.set_xticks([])
    ax.grid(alpha=0.25)
fig.suptitle("« Rugueux » en images : même variance totale, quatre textures", fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(work / "figures/fig5_roughness.svg", dpi=140)
plt.close(fig)
print("ok")
