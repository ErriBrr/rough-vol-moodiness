"""
Test de stabilite : chaque indice rejete-t-il la null dans les DEUX moities
de son echantillon (2048 jours chacune) ? Une multifractalite genu scaling
doit y apparaatre deux fois ; un effet de regime (crise isolee) n'apparait
que dans la moitie qui la contient.
"""
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(7)

N_HALF = 2048
QS_FIT = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
QS_WL = np.array([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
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

df = pd.read_csv(work / "data/oxfordmanrealizedvolatilityindices.csv", usecols=["Symbol", "rv5"])
for sym in [".DJI", ".AEX", ".SPX"]:
    s = df[df["Symbol"] == sym]["rv5"].dropna()
    s = s[s > 0]
    X = np.log(s.tail(2 * N_HALF).values)
    for half, lab in [(X[:N_HALF], "moitie 1 (2005-2013, crise 2008)"),
                     (X[N_HALF:], "moitie 2 (2013-2022, COVID)")]:
        z = zeta_from_leaders(half, QS_WL)
        H_WL = z[1.0]
        b_obs = b_of(half)
        b_null = np.array([b_of(fbm(N_HALF, H_WL, rng)) for _ in range(100)])
        p = np.mean(b_null <= b_obs)
        print(f"{sym} {lab} : H_WL={H_WL:.3f} b={b_obs:+.4f} "
              f"null mean={b_null.mean():+.4f} q05={np.quantile(b_null,0.05):+.4f} p={p:.3f}", flush=True)
