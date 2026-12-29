"""Mean ratio of neighbouring spacings of random matrix level lists after random removal of levels.

80 real symmetric Gaussian matrices of size 500. From the middle of each spectrum a list is thinned,
keeping each level independently with probability `keep`, and the first 100 survivors are used.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


def ratio(E):
    s = np.diff(E)
    return float(np.mean(np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])))


rng = np.random.default_rng(7)
keeps = (1.0, 0.9, 0.8, 0.7, 0.6)
out = {k: [] for k in keeps}
n = 500
for draw in range(80):
    a = rng.standard_normal((n, n))
    ev = np.linalg.eigvalsh((a + a.T) / 2)[150:350]
    u = rng.random(len(ev))
    for k in keeps:
        survivors = ev[u < k][:100]
        assert len(survivors) == 100 or k < 0.6, (draw, k, len(survivors))
        out[k].append(ratio(survivors))
for k in keeps:
    r = np.array(out[k])
    print(f"keep {k:.1f}  mean ratio {r.mean():.3f}  share at or below 0.464: {np.mean(r <= 0.464):.3f}")
