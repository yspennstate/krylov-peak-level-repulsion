"""s-wave resonance energies from the MF=2 MT=151 section of ENDF-6 files (LRU=1; LRF 1, 2, 3, 7).

usage: parse_endf.py <folder with .endf files> <out.json>
"""
import glob, json, os, re, sys

NUM = re.compile(r"^([+-]?\d*\.?\d+)([+-]\d+)$")


def num(s):
    s = s.strip().replace(" ", "")
    if not s:
        return 0.0
    m = NUM.match(s)
    return float(m.group(1) + "e" + m.group(2)) if m else float(s)


class Reader:
    def __init__(self, path):
        self.lines = []
        with open(path, encoding="ascii", errors="replace") as f:
            for ln in f:
                if len(ln) >= 75 and ln[70:72].strip() == "2" and ln[72:75].strip() == "151":
                    self.lines.append(ln)
        self.i = 0

    def cont(self):
        ln = self.lines[self.i]
        self.i += 1
        return [num(ln[11 * k:11 * k + 11]) for k in range(6)]

    def values(self, n):
        out = []
        while len(out) < n:
            out += self.cont()
        return out[:n]

    def lst(self):
        head = self.cont()
        return head, self.values(int(head[4]))


def read(path):
    r = Reader(path)
    r.cont()
    r.cont()                                   # isotope header
    first = r.cont()                           # first energy range
    el, eh, lru, lrf, nro = first[0], first[1], int(first[2]), int(first[3]), int(first[4])
    assert lru == 1, "no resolved range"
    if nro:
        head = r.cont()
        nr, np_ = int(head[4]), int(head[5])
        r.values(2 * nr)
        r.values(2 * np_)
    levels, spi = [], None
    if lrf in (1, 2, 3):
        head = r.cont()
        spi, nls = head[0], int(head[4])
        for _ in range(nls):
            h = r.cont()
            L, nrs = int(h[2]), int(h[5])
            vals = r.values(int(h[4]))
            if L == 0:
                for k in range(nrs):
                    levels.append((vals[6 * k], abs(vals[6 * k + 1])))
    elif lrf == 7:
        head = r.cont()
        njs = int(head[4])
        r.lst()                                # particle pairs
        for _ in range(njs):
            h, ch = r.lst()                    # channels of the spin group
            aj, nch = abs(h[0]), int(h[5])
            ls = [int(ch[6 * k + 1]) for k in range(nch)]
            res = r.cont()
            nrsa, nx = int(res[3]), int(res[4])
            vals = r.values(int(res[4])) if int(res[4]) else r.cont()
            width = nx // max(1, int(res[5])) if int(res[5]) else 6
            stride = 6 * ((nch + 1 + 5) // 6)
            if 0 in ls and aj == 0.5:
                for k in range(nrsa):
                    levels.append((vals[stride * k], aj))
    else:
        raise ValueError("LRF %d" % lrf)
    return {"LRF": lrf, "SPI": spi, "EL": el, "EH": eh, "levels": sorted(levels)}


def main(folder, out):
    res = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.endf"))):
        name = os.path.basename(p)[:-5]
        try:
            d = read(p)
        except Exception as ex:
            print(name, "FAILED", type(ex).__name__, ex)
            continue
        E = [e for e, j in d["levels"] if 0 < e <= d["EH"]]
        Js = sorted({j for e, j in d["levels"]})
        res[name] = {"LRF": d["LRF"], "EH": d["EH"], "J": Js, "E": E}
        print("%-16s LRF=%d SPI=%s EH=%g s-wave in (0,EH]: %d  J=%s  repeated=%d" % (
            name, d["LRF"], d["SPI"], d["EH"], len(E), Js, len(E) - len(set(E))))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
