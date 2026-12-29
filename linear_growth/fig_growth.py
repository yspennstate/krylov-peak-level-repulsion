"""Figure for the linear growth section: exact window averages against the two bounds."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def phases(E, T):
    """(e^{i(E_a-E_b)T}-1)/(i(E_a-E_b)T), equal to 1 on the diagonal."""
    x = (E[:, None] - E[None, :]) * T
    f = np.ones_like(x, dtype=complex)
    m = np.abs(x) > 1e-11
    f[m] = (np.exp(1j * x[m]) - 1) / (1j * x[m])
    return f


def lanczos(E, c):
    N = len(E)
    Q = np.zeros((N, N))
    Q[:, 0] = c
    for n in range(1, N):
        v = E * Q[:, n - 1]
        for _ in range(2):
            v -= Q[:, :n] @ (Q[:, :n].T @ v)
        Q[:, n] = v / np.linalg.norm(v)
    return Q


fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))

M = 300
k = np.arange(M, dtype=float)
legendre_b = k[1:] / np.sqrt(4 * k[1:] ** 2 - 1)
Ts = np.linspace(1, 100, 34)
for name, b, moment, colour in (("semicircle", np.ones(M - 1), 16 / (3 * np.pi), "C0"),
                                ("flat", legendre_b, 1.0, "C1")):
    E, V = np.linalg.eigh(np.diag(b, 1) + np.diag(b, -1))
    c = V[0]
    n = (V.T * k) @ V
    krylov, best = [], []
    for T in Ts:
        rho = np.outer(c, c) * phases(E, T)
        krylov.append(float(np.real(np.sum(rho.conj() * n))))
        lam = np.linalg.eigvalsh(rho)[::-1]
        best.append(float(k @ lam))
    ax[0].plot(Ts, krylov, color=colour, label=f"{name}: Krylov basis")
    ax[0].plot(Ts, best, "o", color=colour, ms=3.5, label=f"{name}: smallest over all bases")
    ax[0].plot(Ts, Ts * moment / (2 * np.pi) - 0.5, "--", color=colour, label=f"{name}: bound")
ax[0].set_xlabel("$T$")
ax[0].set_ylabel(r"average of $\langle\mathcal{N}\rangle$ over $[0,T]$")
ax[0].set_title("(a) spectral density")
ax[0].legend(fontsize=7.5)

rng = np.random.default_rng(1)
N = 60
spectra = (("equally spaced", np.arange(N) / N * 4, "C0"),
           ("jittered", (np.arange(N) + 0.6 * rng.random(N)) / N * 4, "C1"),
           ("independent", np.sort(rng.random(N)) * 4, "C2"))
Ts = np.logspace(0, 5, 70)
c = np.full(N, 1 / np.sqrt(N))
for name, E, colour in spectra:
    delta = np.min(np.diff(E))
    Q = lanczos(E, c)
    n = (Q * np.arange(N)) @ Q.T
    avg = [float(np.real(np.sum((np.outer(c, c) * phases(E, T)).conj() * n))) for T in Ts]
    bound = N / (2 * (1 + 2 * np.pi / (delta * Ts))) - 0.5
    ax[1].plot(Ts, avg, color=colour, label=name)
    ax[1].plot(Ts, np.maximum(bound, 0), "--", color=colour)
ax[1].set_xscale("log")
ax[1].set_xlabel("$T$")
ax[1].set_title("(b) 60 levels (dashed: large sieve bound)")
ax[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, "..", "figs", "growth.pdf"))
print("saved")
