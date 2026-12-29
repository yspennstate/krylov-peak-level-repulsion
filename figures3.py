"""Figure for the double well V = x^4/4 - 3x^2/2, where the spectrum has two intervals.

The levels of the beta ensemble with density  prod |x_i - x_j|^beta exp(-(beta N/2) sum V(x_i))  are sampled by
Metropolis moves of one level at a time. Start state: equal weights on all levels.
"""
import numpy as np

import krylov as kr
from krylov import plt

kr.start("figures3.out")
say = kr.say


def V(x):
    return x ** 4 / 4 - 1.5 * x ** 2


def chain_of_samples(rng, N, beta, count, burn=3000, thin=100, step=0.08):
    x = np.concatenate([rng.uniform(-2.1, -1.1, N // 2), rng.uniform(1.1, 2.1, N - N // 2)])
    accepted = tried = 0
    for sweep in range(burn + count * thin):
        for i in rng.permutation(N):
            new = x[i] + step * rng.standard_normal()
            old_d, new_d = np.abs(x[i] - x), np.abs(new - x)
            old_d[i] = new_d[i] = 1.0
            gain = beta * np.sum(np.log(new_d / old_d)) - beta * N / 2 * (V(new) - V(x[i]))
            tried += 1
            if np.log(rng.random()) < gain:
                x[i] = new
                accepted += 1
        if sweep >= burn and (sweep - burn) % thin == 0:
            yield np.sort(x), accepted / tried


N, COUNT = 100, 30
tau = np.linspace(0.0, 3.0, 481)
hist = []
for beta, style, name in ((1, "-", r"$\beta=1$"), (2, "--", r"$\beta=2$"), (4, "-.", r"$\beta=4$")):
    rng = np.random.default_rng(40 + beta)
    curve, mean, rate = 0, 0, 0
    for E, rate in chain_of_samples(rng, N, beta, COUNT, step=0.12 / np.sqrt(beta)):
        ch = kr.Chain(E, np.ones(N))
        curve = curve + ch.K(tau * N) / N
        mean += ch.mean / N
        if beta == 2:
            hist.extend(E)
    curve, mean = curve / COUNT, mean / COUNT
    t, top, excess = kr.peak_of(tau, curve, mean)
    say("f15 double well beta=%d N=%d samples=%d acceptance %.2f: peak tau=%.3f K/N=%.4f excess=%.3f mean/N=%.4f"
        % (beta, N, COUNT, rate, t, top, excess, mean))
    plt.plot(tau, curve, style, label=name)
plt.axhline(0.5, color="grey", lw=0.8)
plt.xlabel(r"$t/N$")
plt.ylabel(r"$K(t)/N$")
plt.legend(loc="lower right")
inset = plt.gca().inset_axes([0.56, 0.3, 0.4, 0.26])
inset.hist(hist, bins=40, color="grey")
inset.set_title("levels", fontsize=9)
inset.set_yticks([])
inset.tick_params(labelsize=8)
kr.save("double_well")
say("done")
