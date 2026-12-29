"""Figures 1 to 6: ensembles, temperatures, area, one matrix, size, close pairs."""
import numpy as np
import matplotlib.pyplot as plt
import krylov
from krylov import *

krylov.start("figures1.out")
tau = np.linspace(0, 4, 321)
N, S = 300, 12

# 1. ensembles, maximally entangled state
plt.figure()
for name, levels, beta in (("GOE", beta_levels, 1), ("GUE", beta_levels, 2), ("GSE", beta_levels, 4),
                           ("independent levels", independent_levels, None)):
    k, m = averaged(levels, N, beta, S, tau)
    plt.plot(tau, k, label=name)
    say("f1", name, "peak tau=%.3f K/N=%.4f excess=%.3f" % peak_of(tau, k, m), "mean/N=%.4f" % m)
plt.axhline(0.5, color="k", lw=0.8, ls=":")
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
plt.legend(loc="lower right")
save("ensembles")

# 2. temperatures
plt.figure()
for i, bt in enumerate((0.0, 0.5, 1.0, 2.0)):
    k, m = averaged(beta_levels, N, 2, S, tau, weight=lambda r, E: np.exp(-bt * E))
    line, = plt.plot(tau, k, label=r"$\beta_T=%g$" % bt)
    plt.axhline(m, color=line.get_color(), lw=0.8, ls=":")
    say("f2 beta_T", bt, "peak tau=%.3f K/N=%.4f excess=%.3f" % peak_of(tau, k, m), "mean/N=%.4f" % m)
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
plt.legend(loc="lower right")
save("temperatures")

# 3. the area
ells = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0])
plt.figure()
for name, levels, beta in (("GOE", beta_levels, 1), ("GUE", beta_levels, 2),
                           ("independent levels", independent_levels, None)):
    rng = np.random.default_rng(5)
    acc = 0
    for _ in range(60):
        ch = Chain(levels(rng, 200, beta), np.ones(200))
        acc = acc + np.array([ch.area(l / 200) / 200 for l in ells])
    a = -acc / 60
    plt.loglog(ells, a, "o-", label=name)
    say("f3", name, "-A/N at ell", ", ".join("%g:%.5f" % (l, v) for l, v in zip(ells, a)))
plt.loglog(ells, 0.14 * ells, "k:", lw=1, label=r"slope 1")
plt.loglog(ells, 0.05 * ells ** 2, "k--", lw=1, label=r"slope 2")
plt.xlabel(r"$\ell=\lambda N$")
plt.ylabel(r"$-A(\lambda)/N$")
plt.legend()
save("area")

# 4. one matrix, long times
rng = np.random.default_rng(11)
ch = Chain(beta_levels(rng, 400, 2), np.ones(400))
t1 = np.linspace(0, 12, 1600)
k1 = ch.K(t1 * 400) / 400
plt.figure()
plt.plot(t1, k1, lw=0.8)
plt.axhline(ch.mean / 400, color="k", lw=0.9, ls=":")
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
say("f4 one GUE N=400 max", k1.max(), "mean", ch.mean / 400, "after tau=4: min %.4f max %.4f"
    % (k1[t1 > 4].min(), k1[t1 > 4].max()))
save("one_matrix")

# 5. size dependence
sizes = [25, 50, 100, 200, 400]
plt.figure()
for name, levels, beta in (("GOE", beta_levels, 1), ("GUE", beta_levels, 2), ("independent levels",
                                                                               independent_levels, None)):
    ex = []
    for n in sizes:
        k, m = averaged(levels, n, beta, max(8, 1600 // n), tau, seed=2)
        ex.append(k.max() / m - 1)
    plt.semilogx(sizes, ex, "o-", label=name)
    say("f5", name, "excess by N", ", ".join("%d:%.4f" % p for p in zip(sizes, ex)))
plt.xticks(sizes, sizes)
plt.minorticks_off()
plt.xlabel(r"$N$")
plt.ylabel(r"$\max_t\,\mathbb{E}K(t)/\mathbb{E}\bar K-1$")
plt.legend(loc="center", bbox_to_anchor=(0.5, 0.36))   # between the two bands of points
save("sizes")

# 6. close pairs
bins = np.linspace(0, 2, 41)
mid = (bins[1:] + bins[:-1]) / 2
plt.figure()
for name, levels, beta in (("GUE", beta_levels, 2), ("GOE", beta_levels, 1),
                           ("independent levels", independent_levels, None)):
    rng = np.random.default_rng(7)
    h = 0
    for _ in range(400):
        E = levels(rng, 200, beta)
        dif = 200 * np.abs(E[:, None] - E[None, :])[np.triu_indices(200, 1)]
        h = h + np.histogram(dif, bins)[0]
    dens = h / (400 * 200) / (bins[1] - bins[0])
    plt.plot(mid, dens, label=name)
    say("f6", name, "pair density at s=0.025, 0.125, 0.525", dens[0], dens[2], dens[10])

plt.ylim(0, 0.3)
plt.xlabel(r"$s=N\,|E_a-E_b|$")
plt.ylabel("density of pairs per level")
plt.legend(loc="upper left")
save("pairs")


