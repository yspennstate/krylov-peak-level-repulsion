"""Pull chosen members out of the remote ENDF/B-VIII.0 neutron zip with range requests."""
import io, sys, os, zipfile, urllib.request, shutil

URL = "https://www.nndc.bnl.gov/endf-b8.0/zips/ENDF-B-VIII.0_neutrons.zip"
BLOCK = 1 << 18


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.cache, self.fetched = url, 0, {}, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a, b = i * BLOCK, min((i + 1) * BLOCK, self.size) - 1
            req = urllib.request.Request(self.url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=%d-%d" % (a, b)})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            assert len(data) == b - a + 1, "range not honoured"
            self.fetched += len(data)
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = data
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = []
        while n:
            i, off = divmod(self.pos, BLOCK)
            piece = self._block(i)[off:off + n]
            out.append(piece)
            self.pos += len(piece)
            n -= len(piece)
        return b"".join(out)


def main(dest, wanted):
    f = RangeFile(URL)
    with zipfile.ZipFile(f) as z:
        names = z.namelist()
        for w in wanted:
            hits = [n for n in names if os.path.basename(n).endswith(w + ".endf")]
            if len(hits) != 1:
                print("no unique member for", w, hits[:3])
                continue
            target = os.path.join(dest, os.path.basename(hits[0]))
            if os.path.exists(target):
                print("have", os.path.basename(target))
                continue
            with z.open(hits[0]) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 16)
            print(os.path.basename(target), os.path.getsize(target))
    print("downloaded bytes", f.fetched)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
