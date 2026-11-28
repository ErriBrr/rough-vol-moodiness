"""
Meta-analyse : test monofractal vs multifractal sur les 31 indices de l'Oxford-Man.
Usage : python meta_indices.py <start> <end>   (chunks d'indices, 0-indexe)
Sortie : meta_part_<start>_<end>.json
"""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(31)

N_USE = 4096
N_NULL = 100
QS_WL = np.array([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
QS_FIT = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
QS_INC = np.array([0.5, 1.0, 2.0, 3.0])
TAUS_INC = np.array([1, 2, 4, 8, 16, 32, 64, 128])
A_FIT = np.stack([QS_FIT, QS_FIT ** 2], axis=1)

# ---------------- noyau (memes fonctions que real_spx.py) ----------------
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

def zeta_increments(x, qs, taus):
    out = {}
    for q in qs:
        m = [np.mean(np.abs(x[t:] - x[:-t]) ** q) for t in taus]
        out[q] = np.polyfit(np.log2(taus), np.log2(m), 1)[0]
    return out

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

# ---------------- donnees ----------------
start, end = int(sys.argv[1]), int(sys.argv[2])
df = pd.read_csv(work / "data/oxfordmanrealizedvolatilityindices.csv", usecols=["Symbol", "rv5"])
symbols = sorted(df["Symbol"].unique())
print(f"{len(symbols)} indices ; chunk [{start}, {end})", flush=True)

out = []
for sym in symbols[start:end]:
    s = df[df["Symbol"] == sym]["rv5"].dropna()
    n_zero = int((s <= 0).sum())
    s = s[s > 0]
    if len(s) < N_USE:
        print(f"{sym} : ignore ({len(s)} jours < {N_USE})", flush=True)
        out.append({"sym": sym, "ok": False, "n": int(len(s))})
        continue
    X = np.log(s.tail(N_USE).values)
    z_inc = zeta_increments(X, QS_INC, TAUS_INC)
    H_inc = float(z_inc[1.0])
    lin_dev = float(max(abs(z_inc[q] - q * H_inc) for q in QS_INC))
    z_WL = zeta_from_leaders(X, QS_WL)
    H_WL = float(z_WL[1.0])
    z_fit = np.array([z_WL[q] for q in QS_FIT])
    a_obs, b_obs = np.linalg.lstsq(A_FIT, z_fit, rcond=None)[0]
    # null monofractale : 100 fBm au H_WL de l'indice
    b_null = []
    for _ in range(N_NULL):
        z_sim = zeta_from_leaders(fbm(N_USE, H_WL, rng), QS_FIT)
        zf = np.array([z_sim[q] for q in QS_FIT])
        b_null.append(np.linalg.lstsq(A_FIT, zf, rcond=None)[0][1])
    b_null = np.array(b_null)
    p_val = float(np.mean(b_null <= b_obs))
    out.append({
        "sym": sym, "ok": True, "n": int(len(s)), "n_zero": n_zero,
        "H_inc": H_inc, "lin_dev": lin_dev, "H_WL": H_WL,
        "a_obs": float(a_obs), "b_obs": float(b_obs),
        "b_null_mean": float(b_null.mean()),
        "b_null_q05": float(np.quantile(b_null, 0.05)),
        "b_null_q95": float(np.quantile(b_null, 0.95)),
        "p_val": p_val,
    })
    print(f"{sym} : H_inc={H_inc:.3f} H_WL={H_WL:.3f} b={b_obs:+.4f} p={p_val:.3f}", flush=True)

with open(work / f"results/meta_part_{start}_{end}.json", "w") as f:
    json.dump(out, f, indent=1)
print("chunk sauvegarde", flush=True)
