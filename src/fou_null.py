"""
Null fOU (retour a la moyenne, le vrai modele RFSV) : la courbure observee
vient-elle de la multifractalite ou de la stationnarite ?
Pour DJI, AEX, SPX : b_null sous fOU calibre (H appari, std appari, demi-vie 1 an / 5 ans)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

work = Path(__file__).resolve().parents[1]  # repo root
rng = np.random.default_rng(99)

N_USE = 4096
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

def simulate_fou(n, H, kappa, sigma_stat, rng):
    """fOU discretise : Y_{k+1} = Y_k - kappa*Y_k + eta_k, Var_stat ~ sigma_eta^2/(2 kappa)."""
    sigma_eta = sigma_stat * np.sqrt(2 * kappa)
    eta = sigma_eta * fgn(n - 1, H, rng)
    Y = np.zeros(n)
    y = 0.0
    for k in range(n - 1):
        y = y * (1 - kappa) + eta[k]
        Y[k + 1] = y
    return Y

def b_of(x):
    z = zeta_from_leaders(x, QS_FIT)
    zf = np.array([z[q] for q in QS_FIT])
    return np.linalg.lstsq(A_FIT, zf, rcond=None)[0][1]

df = pd.read_csv(work / "data/oxfordmanrealizedvolatilityindices.csv", usecols=["Symbol", "rv5"])
out = {}
for sym, b_obs in [(".DJI", -0.0120), (".AEX", -0.0151), (".SPX", -0.0077)]:
    s = df[df["Symbol"] == sym]["rv5"].dropna()
    s = s[s > 0]
    X = np.log(s.tail(N_USE).values)
    sig = X.std()
    H_WL = None
    for part in ["meta_part_0_8.json", "meta_part_8_16.json", "meta_part_16_24.json", "meta_part_24_31.json"]:
        for r in json.load(open(work / "results" / part)):
            if r.get("sym") == sym:
                H_WL = r["H_WL"]
    print(f"{sym} : H_WL={H_WL:.3f}, std(X)={sig:.3f}, b_obs={b_obs:+.4f}", flush=True)
    res = {"b_obs": b_obs}
    for label, T_half in [("fOU demi-vie 1 an", 252), ("fOU demi-vie 5 ans", 252 * 5)]:
        kappa = np.log(2) / T_half
        bs = [b_of(simulate_fou(N_USE, H_WL, kappa, sig, rng)) for _ in range(100)]
        bs = np.array(bs)
        res[label] = {"mean": float(bs.mean()), "q05": float(np.quantile(bs, 0.05)),
                      "q95": float(np.quantile(bs, 0.95)), "p": float(np.mean(bs <= b_obs))}
        print(f"   {label} : b_null mean={bs.mean():+.4f} [q05 {np.quantile(bs,0.05):+.4f}, q95 {np.quantile(bs,0.95):+.4f}] p={np.mean(bs <= b_obs):.3f}", flush=True)
    out[sym] = res

json.dump(out, open(work / "results/fou_null.json", "w"), indent=1)
print("ok")
