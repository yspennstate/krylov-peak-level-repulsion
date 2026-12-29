"""Test the integration by parts behind the repulsion lemma, on the Gaussian beta ensemble (V = x^2/2).

With f(d) = sign(d) g(|d|), g(d) = min(d^-r, a^(1-r)/d), a = 1/N, and sums over the eigenvalues x_i:

    E sum_{i != j} [beta g(|d|)/|d| + g'(|d|)]  +  beta E sum_{triples} Phi  =  A,
    Phi = (g(p+q)(p+q)^2 - g(p) p^2 - g(q) q^2) / (p q (p+q)) >= 0,   p, q the two gaps of the triple,
    A = (beta N / 2) E sum_{i<j} |d_ij| g(|d_ij|).

For r = 1 and beta > 1 this is  E sum_{i != j} d^-2 = beta N^2 (N-1) / (4 (beta-1)).
"""
import itertools

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal

import krylov as kr
from krylov import plt

kr.start("check_repulsion.out")
say = kr.say


def samples(rng, N, beta, S):
    return np.array([kr.beta_levels(rng, N, beta) for _ in range(S)])


def terms(X, beta, r):
    S, N = X.shape
    a = 1.0 / N
    g = lambda d: np.where(d < a, d ** -r, a ** (1 - r) / d)
    dg = lambda d: np.where(d < a, -r * d ** (-r - 1), -a ** (1 - r) / d ** 2)
    i, j = np.triu_indices(N, 1)
    D = np.abs(X[:, i] - X[:, j])
    two = 2 * np.sum(beta * g(D) / D + dg(D), axis=1)
    A = beta * N / 2 * np.sum(D * g(D), axis=1)
    tri = np.array(list(itertools.combinations(range(N), 3)), dtype=int).reshape(-1, 3)
    p = X[:, tri[:, 1]] - X[:, tri[:, 0]]
    q = X[:, tri[:, 2]] - X[:, tri[:, 1]]
    Phi = (g(p + q) * (p + q) ** 2 - g(p) * p ** 2 - g(q) * q ** 2) / (p * q * (p + q))
    return two, beta * Phi.sum(axis=1), A, Phi.min(initial=0.0)


rng = np.random.default_rng(11)
for beta, r in ((1, 0.25), (2, 0.5), (4, 0.75), (4, 1.0)):
    for N in (2, 6, 12):
        two, tri, A, low = terms(samples(rng, N, beta, 40000), beta, r) if N > 2 else terms(
            samples(rng, N, beta, 200000), beta, r)
        diff = two + tri - A
        say("beta=%d r=%.2f N=%2d  two=%9.3f three=%9.3f A=%9.3f  (two+three-A)/A = %+.4f +- %.4f  min Phi %.1e"
            % (beta, r, N, two.mean(), tri.mean(), A.mean(), diff.mean() / A.mean(),
               diff.std() / np.sqrt(len(diff)) / A.mean(), low))

# the resulting count of close pairs against its bound, per level
for beta, r in ((1, 0.9), (2, 1.0), (4, 1.0)):
    for N in (10, 100):
        X = samples(rng, N, beta, 4000 if N == 10 else 1500)
        gaps = np.abs(X[:, :, None] - X[:, None, :])[:, ~np.eye(N, dtype=bool)] * N
        for s in (0.1, 0.5, 1.0):
            count = (gaps < s).sum(axis=1).mean() / N
            bound = beta * s ** (1 + r) / (4 * (beta - r))
            say("beta=%d r=%.1f N=%3d s=%.1f  close pairs per level %.5f  bound %.5f  ratio %.3f"
                % (beta, r, N, s, count, bound, count / bound))

ss = np.logspace(-0.7, 0, 15)
for beta, r, mark in ((1, 0.9, "o"), (2, 1.0, "s"), (4, 1.0, "^")):
    X = samples(np.random.default_rng(20 + beta), 100, beta, 1500)
    gaps = np.abs(X[:, :, None] - X[:, None, :])[:, ~np.eye(100, dtype=bool)] * 100
    count = np.array([(gaps < v).sum() for v in ss]) / (len(X) * 100)
    line = plt.loglog(ss, beta * ss ** (1 + r) / (4 * (beta - r)), label=r"bound, $\beta=%d$" % beta)[0]
    keep = count > 0
    plt.loglog(ss[keep], count[keep], mark, color=line.get_color(), label=r"sampled, $\beta=%d$" % beta)
plt.xlabel(r"$s$, in units of $1/N$")
plt.ylabel("close ordered pairs per eigenvalue")
plt.legend(fontsize=8, ncol=3)
kr.save("count")
say("done")
