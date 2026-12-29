"""Figure: complexity of measured s-wave neutron resonance levels (equal weights).

Reads measured.json (written by analyze_levels.py) and writes ../figs/nuclear.pdf.
Run from any folder: python fig_nuclear.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "measured.json"), encoding="utf-8"))
T = np.array(d["T"])
W = 8


def smooth(k):
    c = np.concatenate([[0.0], np.cumsum(k)])
    i = np.arange(W, len(k) - W)
    return (c[i + W + 1] - c[i - W]) / (2 * W + 1)


def label(name):
    z, sym, a = name[2:].split("_")
    return r"$^{%s}$%s" % (a, sym)


ts = T[W:-W]
fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.9))

a = ax[0]
for name, row in d["first100"].items():
    a.plot(ts, smooth(np.array(row["k"])), color="0.6", lw=0.8)
mean = np.mean([smooth(np.array(r["k"])) for r in d["first100"].values()], axis=0)
a.plot(ts, mean, color="k", lw=2.0, label="measured, mean of 7")
a.plot([], [], color="0.6", lw=0.8, label="each nucleus")
a.plot(ts, smooth(np.array(d["surrogates"]["goe"]["curve"])), color="C0", lw=1.6, ls="--", label="random matrices")
a.plot(ts, smooth(np.array(d["surrogates"]["poisson"]["curve"])), color="C3", lw=1.6, ls="-.", label="independent levels")
a.axhline(1.0, color="k", lw=0.8, ls=":")
a.set_xscale("log")
a.set_xlim(0.2, ts[-1])
a.set_ylim(0.0, 1.25)
a.set_xlabel("time (unfolded mean spacing 1)")
a.set_ylabel("K(t) / long time average")
a.legend(loc="lower right", fontsize=8, frameon=False)

b = ax[1]
for kind, col, text in (("goe", "C0", "random matrices, 5-95%"), ("poisson", "C3", "independent levels, 5-95%")):
    p = np.array(d["surrogates"][kind]["peaks"])
    b.axhspan(np.quantile(p, 0.05), np.quantile(p, 0.95), color=col, alpha=0.15, lw=0, label=text)
b.axvline(0.5307, color="C0", lw=0.8, ls=":")
b.axvline(0.3863, color="C3", lw=0.8, ls=":")
full = d["first100"]
b.plot([r["r"] for r in full.values()], [r["peak"] for r in full.values()], "ko", ms=6, label="first 100 levels")
short = {n: r for n, r in d["whole"].items() if r["N"] < 100}
b.plot([r["r"] for r in short.values()], [r["peak"] for r in short.values()], "o", ms=6, mfc="none", mec="k",
       label="fewer than 100 levels")
b.set_xlim(0.37, 0.57)
b.set_ylim(-0.03, 0.27)
b.set_xlabel("mean ratio of neighbouring spacings")
b.set_ylabel("height of the peak")
b.legend(loc="upper left", fontsize=8, frameon=False)

# A label is placed so that it covers no plotted point and no other label and is clearly nearest its own
# point; where that is impossible it is moved away and joined to its point by a thin leader.
b.set_xlim(0.37, 0.57)
b.set_ylim(-0.03, 0.27)
b.set_xlabel("mean ratio of neighbouring spacings")
b.set_ylabel("height of the peak")
b.legend(loc="upper left", fontsize=8, frameon=False)
fig.tight_layout()
fig.canvas.draw()
ren = fig.canvas.get_renderer()
pts = [tuple(b.transData.transform((r["r"], r["peak"]))) for r in list(full.values()) + list(short.values())]
taken = [b.get_legend().get_window_extent(ren)]
NEAR = [(6, -3), (-32, -3), (-13, 7), (-13, -14), (6, 5), (6, -11), (-32, 5), (-32, -11)]
FAR = [(x, y) for d in (14, 20, 28, 36) for x, y in ((d, d), (-d - 26, d), (d, -d), (-d - 26, -d),
                                                     (-13, d + 8), (-13, -d - 12))]


def gap(box, q):
    return np.hypot(max(box.x0 - q[0], 0, q[0] - box.x1), max(box.y0 - q[1], 0, q[1] - box.y1))


for n, r in sorted(full.items(), key=lambda kv: kv[0]):
    own = tuple(b.transData.transform((r["r"], r["peak"])))
    others = [q for q in pts if np.hypot(q[0] - own[0], q[1] - own[1]) > 1]
    stacked = len(pts) - len(others) > 1
    # three nuclei sit almost on top of each other: their leaders are set by hand so that none crosses
    fixed = {"n-074_W_184": (-30, 28), "n-068_Er_168": (20, 14), "n-068_Er_166": (22, -12)}
    tries = [(o, False) for o in NEAR] + [(o, True) for o in FAR]
    for off, leader in ([(fixed[n], True)] if n in fixed else tries):
        note = b.annotate(label(n), (r["r"], r["peak"]), textcoords="offset points", xytext=off, fontsize=8)
        box = note.get_window_extent(ren)
        note.remove()
        pad = box.padded(2.5)
        free = (not any(pad.contains(*q) for q in pts) and not any(pad.overlaps(o) for o in taken)
                and b.bbox.contains(pad.x0, pad.y0) and b.bbox.contains(pad.x1, pad.y1))
        clear = leader or (not stacked and 1.8 * gap(box, own) < min(gap(box, q) for q in others))
        if free and clear:
            break
    else:
        raise SystemExit("no free position for " + n)
    arrow = {"arrowstyle": "-", "lw": 0.5, "shrinkA": 1, "shrinkB": 3} if leader else None
    b.annotate(label(n), (r["r"], r["peak"]), textcoords="offset points", xytext=off, fontsize=8, arrowprops=arrow)
    taken.append(pad)

out = os.path.join(HERE, "..", "figs", "nuclear.pdf")
fig.savefig(out)
print("wrote", os.path.normpath(out))
