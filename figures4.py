"""Figures 16 to 25. Run from this folder:  python figures4.py        (numpy, scipy, matplotlib; a few minutes)

SMOKE=1 in the environment runs every part at a tiny size into the folder SMOKE_OUT, to test the program.
Writes figs/*.pdf and figures4.out. Seeds are fixed.
"""
import itertools
import os

import numpy as np

import krylov as kr
from krylov import plt

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    os.chdir(os.environ["SMOKE_OUT"])
    os.makedirs("figs", exist_ok=True)
kr.start("figures4.out")
say = kr.say


def size(full, small):
    return small if SMOKE else full


def merged(E, w, tol=1e-9):
    """add the weights of equal levels, drop levels with no weight"""
    order = np.argsort(E)
    E, w = E[order], w[order]
    group = np.concatenate([[0], np.cumsum(np.diff(E) > tol)])
    levels = np.bincount(group, E) / np.bincount(group)
    weights = np.bincount(group, w)
    keep = weights > 1e-13 * weights.sum()
    return levels[keep], weights[keep]


def lanczos(E, w):
    """diagonal and off diagonal entries of H in the Krylov basis, and the basis in the eigenbasis"""
    N = len(E)
    Q = np.zeros((N, N))
    Q[:, 0] = np.sqrt(w / w.sum())
    a, b = np.zeros(N), np.zeros(N - 1)
    for n in range(N):
        v = E * Q[:, n]
        a[n] = Q[:, n] @ v
        for _ in range(2):
            v = v - Q[:, :n + 1] @ (Q[:, :n + 1].T @ v)
        if n + 1 < N:
            b[n] = np.linalg.norm(v)
            Q[:, n + 1] = v / b[n]
    return a, b, Q


def excess_of(levels_and_weights, N, tau):
    curve, mean, count = 0, 0, 0
    for E, w in levels_and_weights:
        ch = kr.Chain(E, w)
        curve = curve + ch.K(tau * N) / N
        mean += ch.mean / N
        count += 1
    curve, mean = curve / count, mean / count
    i = int(np.argmax(curve))
    return curve, mean, tau[i], curve[i] / mean - 1


rng = np.random.default_rng(101)
tau = np.linspace(0.0, 3.0, size(481, 41))

# 16: the position operator in the eigenbasis
N = size(200, 20)
E = kr.beta_levels(rng, N, 2)
ch = kr.Chain(E, np.ones(N))
n_ab = ch.W * N
plt.imshow(np.log10(np.abs(n_ab) / N + 1e-6), cmap="viridis", origin="lower")
plt.colorbar(label=r"$\log_{10}(|n_{ab}|/N)$")
plt.xlabel("level a")
plt.ylabel("level b")
plt.grid(False)
kr.save("position_matrix")
off = np.abs(n_ab - np.diag(np.diag(n_ab)))
say("f16 N=%d: largest diagonal %.3f N, largest off diagonal %.3f N"
    % (N, np.max(np.diag(n_ab)) / N, off.max() / N))

# 17: Lanczos coefficients of the thermofield double
N = size(400, 20)
E = kr.beta_levels(rng, N, 2)
for bt in (0.0, 1.0, 3.0):
    a, b, _ = lanczos(E, np.exp(-bt * E))
    plt.plot(np.arange(1, N) / N, b, label=r"$\beta_T=%g$" % bt)
    say("f17 beta_T=%g: largest b %.4f, b at the middle %.4f" % (bt, b.max(), b[N // 2 - 1]))
plt.xlabel(r"$n/N$")
plt.ylabel(r"$b_n$")
plt.legend()
kr.save("lanczos")

# 18: the state on the chain at four times
N = size(300, 24)
E = kr.beta_levels(rng, N, 2)
a, b, Q = lanczos(E, np.ones(N))
for t in (0.1, 0.4, 0.8, 4.0):
    amp = Q.T @ (np.exp(-1j * E * t * N) / np.sqrt(N))
    p = np.abs(amp) ** 2
    plt.semilogy(np.arange(N) / N, p * N + 1e-6, label=r"$t=%g\,N$" % t, lw=1)
    say("f18 t/N=%g: total probability %.10f, mean position %.4f N" % (t, p.sum(), p @ np.arange(N) / N))
plt.xlabel(r"$n/N$")
plt.ylabel(r"$N\,|\langle\psi_n,\psi(t)\rangle|^2$")
plt.ylim(1e-3, None)
plt.legend()
kr.save("snapshots")

# 19: height of the peak against beta
N, S = size(200, 16), size(30, 2)
betas = [1, 1.5, 2, 3, 4, 6, 8]
heights = []
for beta in betas:
    r = np.random.default_rng(int(1000 * beta))
    _, _, t, x = excess_of(((kr.beta_levels(r, N, beta), np.ones(N)) for _ in range(S)), N, tau)
    heights.append(x)
    say("f19 beta=%g: excess %.4f at tau=%.3f" % (beta, x, t))
plt.plot(betas, heights, "o-")
plt.xlabel(r"$\beta$")
plt.ylabel("height of the peak over the plateau")
plt.ylim(0, None)
kr.save("height_beta")

# 20: height of the peak against temperature
temps = np.linspace(0, 4, size(9, 3))
for beta, style in ((1, "o-"), (2, "s--"), (4, "^-.")):
    r = np.random.default_rng(200 + beta)
    spectra = [kr.beta_levels(r, N, beta) for _ in range(S)]
    hs = []
    for bt in temps:
        _, _, t, x = excess_of(((E, np.exp(-bt * E)) for E in spectra), N, tau)
        hs.append(x)
    say("f20 beta=%d: excess at beta_T=0 %.4f, at beta_T=4 %.4f" % (beta, hs[0], hs[-1]))
    plt.plot(temps, hs, style, label=r"$\beta=%d$" % beta)
plt.xlabel(r"inverse temperature $\beta_T$")
plt.ylabel("height of the peak over the plateau")
plt.ylim(0, None)
plt.legend()
kr.save("height_temperature")

# 21: the two parts of the area
N = size(300, 24)
E = kr.beta_levels(rng, N, 2)
ch = kr.Chain(E, np.ones(N))
lam = 0.1 / N
om = E[:, None] - E[None, :]
kernel = ch.W * lam ** 2 / (lam ** 2 + om ** 2)
np.fill_diagonal(kernel, 0)
deltas = np.logspace(-1, 2, size(60, 10))
near = np.array([np.sum(kernel * np.clip(2 - np.abs(om) * N / d, 0, 1)) for d in deltas]) / N
total = kernel.sum() / N
plt.semilogx(deltas, -near, label="near pairs")
plt.semilogx(deltas, -(total - near), label="far pairs")
plt.axhline(-total, color="grey", lw=0.8, label="all pairs")
plt.xlabel(r"cut $\delta$, in mean spacings")
plt.ylabel(r"$-$ part of $A(\lambda)/N$")
plt.legend()
kr.save("near_far")
say("f21 total -A/N at l=0.1: %.3e" % (-total))

# 22: the inverse square identity
S2 = size(4000, 20)
ns = [2, 4, 8, 16, 32, 64] if not SMOKE else [2, 4]
for beta, mark in ((2, "o"), (4, "^")):
    r = np.random.default_rng(300 + beta)
    means, errs = [], []
    for N in ns:
        v = []
        for _ in range(S2):
            E = kr.beta_levels(r, N, beta)
            d = E[:, None] - E[None, :]
            d = d[~np.eye(N, dtype=bool)]
            v.append(np.sum(d ** -2.0) / (N * N * (N - 1)))
        means.append(np.mean(v))
        errs.append(np.std(v) / np.sqrt(len(v)))
        say("f22 beta=%d N=%d: %.4f +- %.4f, identity %.4f" % (beta, N, means[-1], errs[-1], beta / (4 * (beta - 1))))
    line = plt.errorbar(ns, means, yerr=errs, fmt=mark, label=r"sampled, $\beta=%d$" % beta)
    plt.axhline(beta / (4 * (beta - 1)), color=line[0].get_color(), lw=1)
plt.xscale("log", base=2)
plt.xlabel(r"$N$")
plt.ylabel(r"$E\sum_{i\neq j}d_{ij}^{-2}\,/\,N^2(N-1)$")
plt.legend()
kr.save("identity")

# 23: why the three point terms have a sign
r_exp, N = 0.5, 1.0
g = np.linspace(0.02, 3, size(300, 30))
P, Qd = np.meshgrid(g, g)


def phi(d):
    return np.where(d < 1 / N, d ** (2 - r_exp), N ** (r_exp - 1) * d)


T = (phi(P + Qd) - phi(P) - phi(Qd)) / (P * Qd * (P + Qd))
plt.pcolormesh(P, Qd, np.minimum(T, 3), cmap="viridis", shading="auto")
plt.colorbar(label=r"$T(p,q)$, cut at 3")
plt.xlabel(r"$p$, in units of $1/N$")
plt.ylabel(r"$q$, in units of $1/N$")
plt.grid(False)
kr.save("three_points")
say("f23 r=0.5: smallest T %.2e (nonnegative up to rounding)" % T.min())


# 24: a chaotic and an integrable spin chain
def ising(L, gx, hz):
    """H = sum Z Z + gx sum X + hz sum Z on an open chain, in the sector even under reflection"""
    states = np.arange(2 ** L)
    z = 1 - 2 * ((states[:, None] >> np.arange(L)) & 1)
    H = np.diag((z[:, :-1] * z[:, 1:]).sum(axis=1) + hz * z.sum(axis=1)).astype(float)
    for i in range(L):
        H[states, states ^ (1 << i)] += gx
    mirror = np.array([int(format(s, "0%db" % L)[::-1], 2) for s in states])
    reps = [s for s in states if s <= mirror[s]]
    B = np.zeros((2 ** L, len(reps)))
    for k, s in enumerate(reps):
        B[s, k] += 1
        B[mirror[s], k] += 1
        B[:, k] /= np.linalg.norm(B[:, k])
    return np.linalg.eigvalsh(B.T @ H @ B)


L = size(11, 5)
for gx, hz, name in ((-1.05, 0.5, "chaotic"), (-1.05, 0.0, "integrable")):
    E = ising(L, gx, hz)
    E = E[len(E) // 4: 3 * len(E) // 4]  # the middle half of the spectrum
    E, w = merged(E, np.ones(len(E)))
    d = len(E)
    spacing = (E[-1] - E[0]) / (d - 1)
    ch = kr.Chain(E, w)
    tt = np.linspace(0, 3, size(481, 41)) * 2 * np.pi / spacing / 4
    curve = ch.K(tt) / d
    say("f24 %s L=%d levels %d: excess %.4f" % (name, L, d, curve.max() / (ch.mean / d) - 1))
    plt.plot(tt * spacing * 4 / (2 * np.pi), curve, label=name)
plt.xlabel(r"$t$, in units of a quarter of $2\pi/$mean spacing")
plt.ylabel(r"$K(t)/d$")
plt.legend()
kr.save("spin_chain")

# 25: below beta = 1, where the lemma does not reach
N, S = size(200, 16), size(30, 2)
for beta, style in ((0.1, ":"), (0.25, "-."), (0.5, "--"), (1.0, "-")):
    r = np.random.default_rng(int(400 + 100 * beta))
    curve, mean, t, x = excess_of(((kr.beta_levels(r, N, beta), np.ones(N)) for _ in range(S)), N, tau)
    say("f25 beta=%g: excess %.4f at tau=%.3f" % (beta, x, t))
    plt.plot(tau, curve, style, label=r"$\beta=%g$" % beta)
plt.axhline(0.5, color="grey", lw=0.8)
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
plt.legend(loc="lower right")
kr.save("small_beta")
say("done")
