"""Figures 7 to 11: SYK, moved lattices, sign matrices, the kernel, the chain."""
import numpy as np
import matplotlib.pyplot as plt
import krylov
from krylov import *

krylov.start("figures2.out")
tau = np.linspace(0, 4, 321)
N, S = 300, 12

# 7. SYK
def majoranas(n):
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1.0 + 0j, -1])
    out = []
    for j in range(n // 2):
        for P in (X, Y):
            m = np.eye(1, dtype=complex)
            for i in range(n // 2):
                m = np.kron(m, Z if i < j else (P if i == j else np.eye(2)))
            out.append(m / np.sqrt(2))
    return out


def syk_sector(n):
    """returns a function rng -> levels of one parity sector of the q=4 model"""
    psi = majoranas(n)
    pairs = [(i, j, psi[i] @ psi[j]) for i in range(n) for j in range(i + 1, n)]
    index = {(i, j): m for i, j, m in pairs}
    parity = np.array([bin(s).count("1") % 2 == 0 for s in range(2 ** (n // 2))])
    quad = [(i, j, k, l) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n) for l in range(k + 1, n)]
    sigma = np.sqrt(6.0 / n ** 3)
    terms = [(index[(i, j)][parity][:, parity] @ index[(k, l)][parity][:, parity]) for i, j, k, l in quad]
    stack = np.array(terms, dtype=np.complex64)

    def levels(rng, _N=None, _beta=None):
        J = rng.normal(0, sigma, len(quad))
        H = np.tensordot(J, stack, axes=1)
        return np.linalg.eigvalsh((H + H.conj().T) / 2)

    return levels, int(parity.sum())


plt.figure()
for n in (12, 14, 16):
    levels, dim = syk_sector(n)
    rng = np.random.default_rng(13)
    curve, mean = 0, 0
    distinct = dim
    for _ in range(12):
        E = levels(rng)
        gaps = np.diff(E)
        if np.median(gaps[0::2]) < 1e-9 * np.median(gaps[1::2]):
            E = (E[0::2] + E[1::2]) / 2          # Kramers pairs: one level of the Krylov space each
        distinct = len(E)
        unit = distinct / np.ptp(E) * 4
        ch = Chain(E, np.ones(distinct))
        curve = curve + ch.K(tau * unit) / distinct
        mean += ch.mean / distinct
    curve, mean = curve / 12, mean / 12
    plt.plot(tau, curve, label=r"%d Majoranas, %d levels" % (n, distinct))
    say("f7 SYK", n, "levels", distinct, "peak tau=%.3f K/d=%.4f excess=%.3f" % peak_of(tau, curve, mean))
plt.axhline(0.5, color="k", lw=0.8, ls=":")
plt.xlabel(r"$t\,/\,(4d/\mathrm{width})$")
plt.ylabel(r"$K(t)/d$")
plt.legend(loc="lower right")
save("syk")


# 8. rigidity: from a lattice to independent points
def jittered(a):
    def levels(rng, N, beta=None):
        return np.sort(-2 + 4 * (np.arange(N) + 0.5 + a * rng.uniform(-0.5, 0.5, N)) / N)
    return levels


plt.figure()
for a in (0.0, 0.5, 1.0):
    k, m = averaged(jittered(a), N, None, 6, tau)
    plt.plot(tau, k, label="exact lattice" if a == 0 else "lattice moved by at most %g spacings" % (a / 2))
    say("f8 jitter", a, "peak tau=%.3f K/N=%.4f excess=%.3f" % peak_of(tau, k, m))
k, m = averaged(independent_levels, N, None, 12, tau)
plt.plot(tau, k, label="independent points, semicircle density")
plt.axhline(0.5, color="k", lw=0.8, ls=":")
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=2)
save("lattice")


# 9. Wigner matrix with signs as entries, levels of a window in the bulk
def sign_window(rng, N, beta=None):
    A = rng.choice([-1.0, 1.0], (2 * N, 2 * N))
    A = np.triu(A, 1)
    H = (A + A.T + np.diag(rng.choice([-1.0, 1.0], 2 * N) * np.sqrt(2))) / np.sqrt(2 * N)
    E = np.linalg.eigvalsh(H)
    return E[N // 2:N // 2 + N]


plt.figure()
for n in (100, 200, 400):
    rng = np.random.default_rng(17)
    curve, mean = 0, 0
    for _ in range(12):
        E = sign_window(rng, n)
        ch = Chain(E, np.ones(n))
        curve = curve + ch.K(tau * n * 4 / np.ptp(E)) / n
        mean += ch.mean / n
    curve, mean = curve / 12, mean / 12
    plt.plot(tau, curve, label="%d levels of a %d by %d sign matrix" % (n, 2 * n, 2 * n))
    say("f9 signs", n, "peak tau=%.3f K/n=%.4f excess=%.3f" % peak_of(tau, curve, mean))
plt.axhline(0.5, color="k", lw=0.8, ls=":")
plt.xlabel(r"$t\,/\,(4n/\mathrm{width})$")
plt.ylabel(r"$K(t)/n$")
plt.legend(loc="lower right", fontsize=9)
save("signs")

# 10. the splitting of the kernel
om = np.linspace(-6, 6, 1201)
lam, Delta = 0.5, 1.5
P = lam ** 2 / (lam ** 2 + om ** 2)
chi = np.clip(2 - np.abs(om) / Delta, 0, 1)
plt.figure()
plt.plot(om, P, "k", lw=1, label=r"$P_\lambda(\omega)$")
plt.plot(om, P * chi, label=r"near pairs: $P_\lambda\,\chi(\omega/\Delta)$")
plt.plot(om, P * (1 - chi), label=r"far pairs: $P_\lambda\,(1-\chi(\omega/\Delta))$")
plt.xlabel(r"$\omega=E_a-E_b$")
plt.legend(fontsize=9)
save("split")

# 11. the chain: probability on the sites at several times
rng = np.random.default_rng(19)
E = beta_levels(rng, 300, 2)
c = np.full(300, 300 ** -0.5)
Q = np.zeros((300, 300))
Q[:, 0] = c
for n in range(1, 300):
    v = E * Q[:, n - 1]
    for _ in range(2):
        v -= Q[:, :n] @ (Q[:, :n].T @ v)
    Q[:, n] = v / np.linalg.norm(v)
ts = np.linspace(0, 3, 301)
prob = np.array([np.abs(Q.T @ (c * np.exp(-1j * E * t * 300))) ** 2 for t in ts])
plt.figure()
plt.imshow(np.sqrt(prob.T), origin="lower", aspect="auto", extent=[0, 3, 0, 1], cmap="magma_r")
plt.plot(ts, prob @ np.arange(300) / 300, "c", lw=1.8, label=r"$K(t)/N$")
plt.xlabel(r"$t/N$")
plt.ylabel(r"site $n/N$")
plt.legend(loc="upper right")
plt.grid(False)
save("wave")
say("done")
