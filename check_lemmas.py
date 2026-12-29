"""Test each inequality of the proof numerically and draw two figures.

lem:far    the part of the area from pairs further than Delta against its bound
lem:spread the long time average against its lower bound
thm:main   for one sample, the largest l for which the condition holds (delta chosen at will), and the peak it gives
"""
import numpy as np

import krylov as kr
from krylov import plt

kr.start("check_lemmas.out")
say = kr.say
GAMMA = (20 / 7) ** 0.25


def chi(u):
    return np.clip(2 - np.abs(u), 0, 1)


def far_part(ch, lam, Delta):
    om = ch.E[:, None] - ch.E[None, :]
    W = ch.W * lam ** 2 / (lam ** 2 + om ** 2) * (1 - chi(om / Delta))
    np.fill_diagonal(W, 0)
    return W.sum()


def bmax(ch_E, w):
    """largest off diagonal entry of H in the Krylov basis"""
    c = np.sqrt(w / w.sum())
    q, prev, b, out = c, 0 * c, 0.0, 0.0
    basis = [q]
    for _ in range(len(c) - 1):
        v = ch_E * q
        Q = np.array(basis).T
        for _ in range(2):
            v = v - Q @ (Q.T @ v)
        b = np.linalg.norm(v)
        out = max(out, b)
        q = v / b
        basis.append(q)
    return out


rng = np.random.default_rng(7)

# lem:far and lem:spread on several kinds of spectrum and start state
worst_far, worst_spread = 0.0, np.inf
for trial in range(60):
    N = int(rng.integers(8, 90))
    kind = trial % 4
    if kind == 0:
        E = kr.beta_levels(rng, N, 2)
    elif kind == 1:
        E = kr.independent_levels(rng, N)
    elif kind == 2:
        E = np.linspace(-2, 2, N)
    else:
        E = np.sort(np.concatenate([rng.normal(-1.5, 0.02, N // 2), rng.normal(1.5, 0.02, N - N // 2)]))
    w = rng.gamma(0.3 if trial % 8 < 4 else 5.0, 1.0, N)
    w = w / w.sum()
    ch = kr.Chain(E, w)
    bound_spread = 0.5 * np.floor(1 / (4 * np.sum(w ** 2)))
    if bound_spread > 0:
        worst_spread = min(worst_spread, ch.mean / bound_spread)
    norm = 2 * bmax(E, w)
    for Delta in (0.003, 0.02, 0.1, 0.5):
        for lam in (Delta / 30, Delta / 3, Delta, 5 * Delta, 100 * Delta):
            worst_far = max(worst_far, abs(far_part(ch, lam, Delta)) / (GAMMA * norm * lam ** 2 / Delta ** 3))
say("lem:far     largest (far part)/(bound) over 60 chains, 20 (lambda, Delta): %.4f" % worst_far)
say("lem:spread  smallest average/(lower bound): %.3f" % worst_spread)

# figure 12: far part and bound against Delta, GUE, N = 300
N = 300
E = kr.beta_levels(np.random.default_rng(3), N, 2)
w = np.full(N, 1 / N)
ch = kr.Chain(E, w)
h = bmax(E, w)
lam = 0.25 / N
deltas = np.logspace(-1, 2, 40)
far = np.array([abs(far_part(ch, lam, d / N)) for d in deltas]) / N
bound = GAMMA * 2 * h * lam ** 2 / (deltas / N) ** 3 / N
plt.loglog(deltas, bound, label="the bound of Lemma 2")
plt.loglog(deltas, far, label="the far pairs")
plt.xlabel(r"cut $\delta$, in mean spacings ($\Delta=\delta/N$)")
plt.ylabel("size of the far part / N")
plt.legend()
kr.save("far_bound")
say("fig far_bound: h=%.3f, bound/true at delta=1: %.0f, at delta=10: %.0f"
    % (h, np.interp(1, deltas, bound / far), np.interp(10, deltas, bound / far)))


# thm:main on the same sample: maximally entangled state
N = 300
kappa = ch.mean / N
om = np.abs(E[:, None] - E[None, :]) * N
pairs = om[np.triu_indices(N, 1)]


def R(l, delta):
    close = pairs[pairs < 2 * delta]
    return 2 * np.sum(l ** 2 / (l ** 2 + close ** 2)) / N


deltas = np.linspace(0.3, 6, 115)


def best(l):
    vals = [2 * GAMMA * h * l ** 2 / d ** 3 + R(l, d) for d in deltas]
    i = int(np.argmin(vals))
    return vals[i], deltas[i]


ls = np.logspace(-6, 0, 37)
left = np.array([best(l)[0] for l in ls])
fixed = np.array([2 * GAMMA * h * l ** 2 / l ** 0.5 + R(l, l ** (1 / 6)) for l in ls])
right = ls * kappa ** 2 / (24 * h)
lo, hi = 1e-7, 1.0
for _ in range(50):
    mid = np.sqrt(lo * hi)
    lo, hi = (mid, hi) if best(mid)[0] <= mid * kappa ** 2 / (24 * h) else (lo, mid)
l_best = lo
eps, delta = l_best * kappa ** 2 / (24 * h), best(l_best)[1]
s = np.log(1 / eps) / l_best
tau = np.linspace(0.0, 2.0, 801)
curve = ch.K(tau * N)
say("thm:main    N=300 sample: h=%.3f kappa=%.4f; largest l=%.3e (delta=%.2f) gives eps=%.3e, s=%.3e; "
    "observed excess %.4f at tau=%.3f" % (h, kappa, l_best, delta, eps, s, curve.max() / ch.mean - 1,
                                          tau[np.argmax(curve)]))
ok = np.flatnonzero(fixed <= right)
say("thm:main    with delta=l^(1/6) the condition first holds below l=%s" % ("%.1e" % ls[ok[-1]] if len(ok) else "1e-6"))
plt.loglog(ls, right, color="k", label=r"allowed: $\ell\kappa^2/24h$")
plt.loglog(ls, fixed, "--", label=r"needed, $\delta=\ell^{1/6}$")
plt.loglog(ls, left, label=r"needed, best $\delta$")
plt.axvline(l_best, color="grey", lw=1)
plt.xlabel(r"$\ell=\lambda N$")
plt.ylabel("sides of the condition")
plt.legend()
kr.save("condition")
say("done")
