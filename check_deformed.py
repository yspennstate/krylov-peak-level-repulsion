"""Test  E sum_{i != j} (E_i - E_j)^-2 <= beta^2 N^2 E tr G^2 / (4 sigma^4 (beta-1)^2)  for H = A + sigma G, beta = 2.

G is from the Gaussian unitary ensemble with density exp(-N tr G^2 / 2), so E tr G^2 = N and the right side is
N^3 / sigma^2. A is deterministic: zero, two hugely degenerate levels, or a ladder with norm 5.
"""
import numpy as np

with open("check_deformed.out", "w", encoding="utf-8") as out:
    rng = np.random.default_rng(5)
    for N in (4, 16, 48):
        for name, A in (("zero", np.zeros(N)), ("two levels", np.repeat([-1.0, 1.0], N // 2)),
                        ("ladder", np.linspace(-5, 5, N))):
            for sigma in (0.3, 1.0):
                vals, close = [], []
                for _ in range(1500):
                    X = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2)
                    G = (X + X.conj().T) / np.sqrt(2 * N)
                    E = np.linalg.eigvalsh(np.diag(A) + sigma * G)
                    d = (E[:, None] - E[None, :])[~np.eye(N, dtype=bool)]
                    vals.append(np.sum(d ** -2.0))
                    close.append(np.sum(np.abs(d) * N < 0.5) / N)
                line = ("N=%2d A=%-10s sigma=%.1f  E S / bound = %.3f +- %.3f   close pairs s=0.5: %.5f <= %.5f"
                        % (N, name, sigma, np.mean(vals) / (N ** 3 / sigma ** 2),
                           np.std(vals) / np.sqrt(len(vals)) / (N ** 3 / sigma ** 2), np.mean(close),
                           0.25 / sigma ** 2))
                print(line, flush=True)
                print(line, file=out, flush=True)
