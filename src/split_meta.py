"""
Split-sample meta : chaque indice (>= 4096 jours) est coupe en deux moities de
2048 jours. Pour chaque moitie : H_WL, b_obs (courbure zeta(q)), et p-value
sous null fBm calibree (100 bootstraps au H_WL propre de la moitie).
Usage : python split_meta.py <start> <end>   (chunks d'indices, 0-indexe)
Sortie : split_part_<start>_<end>.json
"""
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(97)

N_USE = 4096
N_HALF = 2048
N_NULL = 100
QS_WL = np.array([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
QS_FIT = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
A_FIT = np.stack([QS_FIT, QS_FIT ** 2], axis=1)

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

def b_of(x):
    z = zeta_from_leaders(x, QS_FIT)
    zf = np.array([z[q] for q in QS_FIT])
    return np.linalg.lstsq(A_FIT, zf, rcond=None)[0][1]

start, end = int(sys.argv[1]), int(sys.argv[2])
df = pd.read_csv(work / "data/oxfordmanrealizedvolatilityindices.csv", usecols=["Symbol", "rv5"])
symbols = sorted(df["Symbol"].unique())
print(f"{len(symbols)} indices ; chunk [{start}, {end})", flush=True)

out = []
for sym in symbols[start:end]:
    s = df[df["Symbol"] == sym]["rv5"].dropna()
    s = s[s > 0]
    if len(s) < N_USE:
        print(f"{sym} : ignore ({len(s)} jours < {N_USE})", flush=True)
        out.append({"sym": sym, "ok": False, "n": int(len(s))})
        continue
    X = np.log(s.tail(N_USE).values)
    rec = {"sym": sym, "ok": True, "n": int(len(s))}
    for half, tag in [(X[:N_HALF], "h1"), (X[N_HALF:], "h2")]:
        H_WL = float(zeta_from_leaders(half, [1.0])[1.0])
        b_obs = float(b_of(half))
        b_null = np.array([b_of(fbm(N_HALF, H_WL, rng)) for _ in range(N_NULL)])
        rec[tag] = {
            "H_WL": H_WL, "b_obs": b_obs,
            "b_null_mean": float(b_null.mean()),
            "b_null_q05": float(np.quantile(b_null, 0.05)),
            "p": float(np.mean(b_null <= b_obs)),
        }
    out.append(rec)
    h1, h2 = rec["h1"], rec["h2"]
    print(f"{sym}: b1={h1['b_obs']:+.4f} p1={h1['p']:.3f} | b2={h2['b_obs']:+.4f} p2={h2['p']:.3f}", flush=True)

with open(work / f"results/split_part_{start}_{end}.json", "w") as f:
    json.dump(out, f, indent=1)
print("chunk sauvegarde", flush=True)
