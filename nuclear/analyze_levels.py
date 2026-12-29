"""Spread complexity of measured s-wave neutron resonance levels against random-matrix and independent levels.

Selection, fixed before any curve was computed: every even-even target with at least 40 s-wave levels
in the resolved range; (A) the whole list, (B) its first 100 levels. Each list is unfolded by a
quadratic least-squares fit of the counting function; surrogates go through the same unfolding.
Start state: equal weights on the levels. Run form: first 100 levels of every list with at least 100 (compared with surrogates of size 100);
whole lists are also computed. usage: analyze_levels.py levels.json out.json
"""
import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

T = np.geomspace(0.02, 40.0, 241)          # unfolded mean spacing 1, Heisenberg time 2 pi
W = 8                                      # smoothing half width in grid points (factor about 1.29)


def unfold(E):
    E = np.sort(np.asarray(E, float))
    u = (E - E[0]) / (E[-1] - E[0])
    n = np.arange(1, len(E) + 1)
    return np.polyval(np.polyfit(u, n, 2), u)


def curve(x, weights=None):
    """K(t)/Kbar for H = diag(x), start vector sqrt(weights)."""
    N = len(x)
    w = np.full(N, 1.0 / N) if weights is None else weights / weights.sum()
    x = x - x.mean()
    Q = np.zeros((N, N))
    q = np.sqrt(w)
    q /= np.linalg.norm(q)
    Q[0] = q
    prev, b = np.zeros(N), 0.0
    for n in range(1, N):
        v = x * q - b * prev
        v -= (q @ v) * q
        for _ in range(2):
            v -= Q[:n].T @ (Q[:n] @ v)
        b = np.linalg.norm(v)
        prev, q = q, v / b
        Q[n] = q
    c = Q[0]
    A = Q * c                              # amplitudes per (site, level)
    pos = np.arange(N, dtype=float)
    kbar = float(pos @ (A * A).sum(axis=1))
    phase = np.outer(x, T)
    re, im = A @ np.cos(phase), A @ np.sin(phase)
    prob = re * re + im * im
    assert abs(prob[:, -1].sum() - 1.0) < 1e-8, "lost orthogonality"
    return (pos @ prob) / kbar


def smooth(k):
    c = np.concatenate([[0.0], np.cumsum(k)])
    idx = np.arange(W, len(k) - W)
    return (c[idx + W + 1] - c[idx - W]) / (2 * W + 1)


def peak(k):
    return float(smooth(k).max() - 1.0)


def spacing_ratio(E):
    s = np.diff(np.sort(E))
    return float(np.mean(np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])))


def goe(N, rng):
    M = 2 * N
    A = rng.standard_normal((M, M))
    ev = np.linalg.eigvalsh((A + A.T) / np.sqrt(2.0))
    lo = (M - N) // 2
    return ev[lo:lo + N]


def surrogate(kind, N, rng):
    if kind == "goe":
        return goe(N, rng)
    if kind == "goe10":                    # one level in ten missed
        x = goe(int(round(N / 0.9)), rng)
        return np.sort(rng.choice(x, N, replace=False))
    return np.sort(rng.uniform(0.0, N, N))  # independent levels


def save(res, out):
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f)
    os.replace(out + '.tmp', out)


def row_for(E):
    x = unfold(E)
    k = curve(x)
    return {'N': len(x), 'Emax_eV': E[-1], 'r': spacing_ratio(E), 'peak': peak(k), 'k': k.tolist()}


def main(src, out, reps=200):
    data = json.load(open(src, encoding='utf-8'))
    res = {'T': T.tolist(), 'first100': {}, 'whole': {}, 'surrogates': {}}
    for name, d in data.items():
        E = sorted(d['E'])
        if len(E) >= 100:
            row = res['first100'][name] = row_for(E[:100])
            save(res, out)
            print('first100', name, 'r=%.3f peak=%.3f Emax=%g' % (row['r'], row['peak'], row['Emax_eV']), flush=True)
    rng = np.random.default_rng(20261225)
    ks = {'goe': [], 'goe10': [], 'poisson': []}
    for rep in range(reps):
        for kind in ks:
            ks[kind].append(curve(unfold(surrogate(kind, 100, rng))))
        if (rep + 1) % 20 == 0 or rep + 1 == reps:
            for kind, v in ks.items():
                p = np.array([peak(k) for k in v])
                res['surrogates'][kind] = {'reps': len(v), 'peaks': p.tolist(), 'curve': np.mean(v, axis=0).tolist()}
                print(kind, len(v), 'peak mean %.3f  5-95%% [%.3f, %.3f]' % (p.mean(), np.quantile(p, .05), np.quantile(p, .95)), flush=True)
            save(res, out)
    for name, d in data.items():
        E = sorted(d['E'])
        if len(E) >= 40:
            row = res['whole'][name] = row_for(E)
            save(res, out)
            print('whole', name, row['N'], 'r=%.3f peak=%.3f' % (row['r'], row['peak']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
