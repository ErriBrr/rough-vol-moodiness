import numpy as np

rng = np.random.default_rng(7)
H, N = 0.1, 5040

def fgn(N, H, rng):
    r = np.zeros(N)
    k = np.arange(N)
    r[0] = 1.0
    r[1:] = 0.5 * ((k[1:] + 1) ** (2 * H) - 2 * k[1:] ** (2 * H) + (k[1:] - 1) ** (2 * H))
    M = int(2 ** np.ceil(np.log2(2 * N - 2)))
    c = np.zeros(M)
    c[:N] = r
    c[M - np.arange(1, N)] = r[1:N]
    lam = np.fft.fft(c).real
    print("min eigenvalue:", lam.min())
    lam = np.maximum(lam, 0)
    W = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
    Z = np.fft.ifft(np.sqrt(lam) * W)[:N]
    return Z.real / np.sqrt(r[0])

x = fgn(N, H, rng)
print("std increments lag1:", x.std())
path = np.cumsum(x)
for d in [1, 2, 4, 8, 16, 32, 64]:
    inc = path[d:] - path[:-d]
    print(f"lag {d:3d}  std {inc.std():.4f}  ratio vs lag1 {inc.std()/ (path[1:]-path[:-1]).std():.3f}  theorie d^H {d**H:.3f}")
