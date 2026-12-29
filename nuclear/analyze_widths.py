"""Same lists with the measured reduced neutron widths as weights, and the unfolding checks.

Weights: Gamma_n / sqrt(E), the overlap of the s-wave neutron channel with each compound level.
Only files with Breit-Wigner or Reich-Moore parameters (LRF 2 and 3) are used for the weights.
usage: analyze_widths.py <members folder> levels.json out.json
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_levels as al
import parse_endf as pe
import numpy as np


def widths(path):
    """{energy: Gamma_n} for the s-wave resonances of an LRF 2 or 3 file."""
    r = pe.Reader(path)
    r.cont()
    r.cont()
    first = r.cont()
    lrf, nro = int(first[3]), int(first[4])
    if lrf not in (2, 3):
        return None
    if nro:
        head = r.cont()
        r.values(2 * int(head[4]))
        r.values(2 * int(head[5]))
    head = r.cont()
    col = 3 if lrf == 2 else 2
    out = {}
    for _ in range(int(head[4])):
        h = r.cont()
        L, nrs = int(h[2]), int(h[5])
        vals = r.values(int(h[4]))
        if L == 0:
            for k in range(nrs):
                out[vals[6 * k]] = abs(vals[6 * k + col])
    return out


def main(folder, levels, outfile):
    data = json.load(open(levels, encoding="utf-8"))
    res = {"unfold": {}, "widths": {}, "surrogates": {}}
    for name, d in data.items():
        E = sorted(d["E"])
        if len(E) < 100:
            continue
        E = np.array(E[:100])
        u = (E - E[0]) / (E[-1] - E[0])
        n = np.arange(1, 101)
        row = res["unfold"][name] = {
            "linear": al.peak(al.curve(np.polyval(np.polyfit(u, n, 1), u))),
            "none": al.peak(al.curve(99.0 * u + 1.0))}
        print("unfold", name, "linear %.3f none %.3f" % (row["linear"], row["none"]), flush=True)
        g = widths(os.path.join(folder, name + ".endf"))
        if g is None:
            continue
        w = np.array([g[e] for e in E]) / np.sqrt(E)
        k = al.curve(al.unfold(E), w)
        w = w / w.sum()
        res["widths"][name] = {"peak": al.peak(k), "k": k.tolist(), "Nsum_w2": float(100 * (w * w).sum())}
        print("widths", name, "peak %.3f N*sum w^2 %.2f" % (res["widths"][name]["peak"], 100 * (w * w).sum()), flush=True)
    rng = np.random.default_rng(2026122502)
    ks = {"goe": [], "poisson": []}
    for rep in range(200):
        for kind in ks:
            x = al.unfold(al.surrogate(kind, 100, rng))
            ks[kind].append(al.curve(x, rng.standard_normal(100) ** 2))
        if (rep + 1) % 25 == 0:
            for kind, v in ks.items():
                p = np.array([al.peak(k) for k in v])
                res["surrogates"][kind] = {"reps": len(v), "peaks": p.tolist(), "curve": np.mean(v, axis=0).tolist()}
                print(kind, len(v), "peak mean %.3f  5-95%% [%.3f, %.3f]" % (p.mean(), np.quantile(p, .05), np.quantile(p, .95)), flush=True)
            al.save(res, outfile)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
