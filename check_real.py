"""Test the two inequalities used for real noise.

(1) sum_i (sum_{|x_i-x_j|>delta} 1/(x_i-x_j))^2 <= C delta^-2 sum_i n_i^2: print the largest ratio seen on random,
    clustered and lattice point sets.
(2) (1/N) E #{i != j : N|x_i-x_j| < s} <= K s^(4/3) for A + sigma G with G from the orthogonal ensemble: print
    count / s^(4/3) for several A and N.
"""
import numpy as np

rng = np.random.default_rng(12)


def ratio(x, delta):
    d = x[:, None] - x[None, :]
    far = np.abs(d) > delta
    f = np.where(far, 1.0 / np.where(far, d, 1.0), 0.0).sum(axis=1)
    n = (~far).sum(axis=1)
    return np.sum(f ** 2) * delta ** 2 / np.sum(n ** 2.0)


with open("check_real.out", "w", encoding="utf-8") as out:
    def say(line):
        print(line, flush=True)
        print(line, file=out, flush=True)

    worst = 0.0
    for trial in range(3000):
        m = int(rng.integers(2, 300))
        kind = trial % 4
        if kind == 0:
            x = rng.random(m)
        elif kind == 1:
            x = rng.choice(rng.random(int(rng.integers(1, 8))), m) + 1e-4 * rng.random(m)
        elif kind == 2:
            x = np.arange(m) / m
        else:
            x = rng.random(m) ** 6
        delta = 10 ** rng.uniform(-4, 0)
        worst = max(worst, ratio(x, delta))
    say("(1) largest ratio over 3000 point sets: %.3f" % worst)
    for N in (16, 64, 200):
        for name, A in (("zero", np.zeros(N)), ("two levels", np.repeat([-1.0, 1.0], N // 2)),
                        ("ladder", np.linspace(-3, 3, N))):
            counts = {0.25: 0.0, 1.0: 0.0}
            draws = 4000 if N < 100 else 400
            for _ in range(draws):
                X = rng.standard_normal((N, N))
                G = (X + X.T) / np.sqrt(2 * N)
                x = np.linalg.eigvalsh(np.diag(A) + 0.5 * G)
                gap = np.abs(x[:, None] - x[None, :])[~np.eye(N, dtype=bool)]
                for s in counts:
                    counts[s] += np.sum(gap * N < s) / N / draws
            say("(2) N=%3d A=%-10s count/s^(4/3): s=0.25 %.3f, s=1 %.3f"
                % (N, name, counts[0.25] / 0.25 ** (4 / 3), counts[1.0]))
