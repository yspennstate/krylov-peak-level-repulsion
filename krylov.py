"""What the two figure programs share.

K(t) is computed exactly from the spectrum and the weights of the start state: Lanczos on diag(E) with full
reorthogonalisation gives the position matrix n_ab, and K(t) = sum c_a c_b n_ab cos((E_a-E_b) t).
The levels of the Gaussian ensembles come from their tridiagonal models, those of SYK from the Hamiltonian.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.6,
                     "figure.figsize": (6.4, 3.9), "savefig.bbox": "tight"})
OUT = None


def say(*a):
    print(*a, flush=True)
    if OUT:
        print(*a, file=OUT, flush=True)


def beta_levels(rng, N, beta):
    """levels of the Gaussian beta ensemble, spectrum [-2, 2] (Dumitriu-Edelman)"""
    d = rng.normal(0, np.sqrt(2), N) / np.sqrt(beta * N)
    e = np.sqrt(rng.chisquare(beta * np.arange(N - 1, 0, -1))) / np.sqrt(beta * N)
    return eigh_tridiagonal(d, e, eigvals_only=True)


def independent_levels(rng, N, beta=None):
    """independent levels with the semicircle density"""
    return np.sort(4 * rng.beta(1.5, 1.5, N) - 2)


class Chain:
    def __init__(self, E, w):
        N = len(E)
        c = np.sqrt(w / w.sum())
        Q = np.zeros((N, N))
        Q[:, 0] = c
        for n in range(1, N):
            v = E * Q[:, n - 1]
            for _ in range(2):
                v -= Q[:, :n] @ (Q[:, :n].T @ v)
            Q[:, n] = v / np.linalg.norm(v)
        self.E = E
        self.W = np.outer(c, c) * ((Q * np.arange(N)) @ Q.T)
        self.mean = np.trace(self.W)

    def K(self, t):
        ph = np.exp(1j * np.outer(t, self.E))
        return np.real(np.sum((ph.conj() @ self.W) * ph, axis=1))

    def area(self, lam):
        om2 = (self.E[:, None] - self.E[None, :]) ** 2
        return np.sum(self.W * lam ** 2 / (lam ** 2 + om2)) - self.mean


def averaged(levels, N, beta, samples, tau, weight=None, seed=1):
    """mean of K(tau N)/N, and of the long time mean over N"""
    rng = np.random.default_rng(seed)
    curve, mean = 0, 0
    for _ in range(samples):
        E = levels(rng, N, beta)
        w = np.ones(N) if weight is None else weight(rng, E)
        ch = Chain(E, w)
        curve = curve + ch.K(tau * N) / N
        mean += ch.mean / N
    return curve / samples, mean / samples


def save(name):
    plt.savefig("figs/%s.pdf" % name)
    plt.close()


def peak_of(tau, k, mean):
    i = int(np.argmax(k))
    return tau[i], k[i], k[i] / mean - 1


def start(name):
    global OUT
    OUT = open(name, "w", encoding="utf-8")
