"""Diagnostic : d'où vient l'ecart H_leaders vs H_increments ?"""
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(11)

df = pd.read_csv(work / "data/spx_rv5.csv", parse_dates=["date"])
N_USE = 4096
X = np.log(df.tail(N_USE)["rv5"].values)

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

def leaders(x, jmax=8):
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

def slope(vals_js, js):
    return np.polyfit(js, vals_js, 1)[0]

print("=== q=1, log2 Z(j) par echelle (j -> lag 2^j jours) ===")
print("j        :", list(range(1, 9)))
L_real = leaders(X)
zr = [np.log2(np.mean(L_real[j])) for j in range(1, 9)]
print("reel     :", np.round(zr, 3))
sims = {}
for H in [0.155, 0.24]:
    v = []
    for _ in range(12):
        sim = np.concatenate([[0.0], np.cumsum(fgn(N_USE - 1, H, rng))])
        Ls = leaders(sim)
        v.append([np.log2(np.mean(Ls[j])) for j in range(1, 9)])
    sims[H] = np.array(v).mean(axis=0)
    print(f"fBm H={H}:", np.round(sims[H], 3))

print("\n=== pentes sur differentes plages ===")
js = np.arange(1, 9)
for lo, hi in [(1, 7), (2, 8), (3, 8), (4, 8)]:
    sel = (js >= lo) & (js <= hi)
    print(f"leaders j in [{lo},{hi}] : reel={slope(np.array(zr)[sel], js[sel]):.3f}"
          f"  fBm(0.155)={slope(sims[0.155][sel], js[sel]):.3f}"
          f"  fBm(0.24)={slope(sims[0.24][sel], js[sel]):.3f}")

print("\n=== increments q=1, log2 m(tau) ===")
taus = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
mr = [np.log2(np.mean(np.abs(X[t:] - X[:-t]))) for t in taus]
print("tau      :", taus)
print("reel     :", np.round(mr, 3))
for H in [0.155, 0.24]:
    v = []
    for _ in range(12):
        sim = np.concatenate([[0.0], np.cumsum(fgn(N_USE - 1, H, rng))])
        v.append([np.log2(np.mean(np.abs(sim[t:] - sim[:-t]))) for t in taus])
    v = np.array(v).mean(axis=0)
    print(f"fBm H={H}:", np.round(v, 3))
    for lo, hi in [(1, 128), (2, 128), (4, 128), (8, 256)]:
        sel = (taus >= lo) & (taus <= hi)
        print(f"   inc tau in [{lo},{hi}] : pente={slope(np.array(mr)[sel], np.log2(taus[sel])):.3f}"
              f"   (sim: {slope(v[sel], np.log2(taus[sel])):.3f})")
