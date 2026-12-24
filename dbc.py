"""Read DATASUS .dbc files (a DBF whose records are PKWARE-DCL 'imploded').
Port of the public blast algorithm (Mark Adler, zlib/contrib/blast)."""
import struct
import numpy as np, pandas as pd
from numba import njit

LIT = [11,124,8,7,28,7,188,13,76,4,10,8,12,10,12,10,8,23,8,9,7,6,7,8,7,6,55,8,23,24,12,11,7,9,11,12,6,7,22,5,7,24,6,11,9,6,7,22,7,11,38,7,9,8,25,11,8,11,9,12,8,12,5,38,5,38,5,11,7,5,6,21,6,10,53,8,7,24,10,27,44,253,253,253,252,252,252,13,12,45,12,45,12,61,12,45,44,173]
LEN = [2,35,36,53,38,23]
DIST = [2,20,53,230,247,151,248]


def _table(rep):
    ln = [x & 15 for x in rep for _ in range((x >> 4) + 1)]
    cnt = np.zeros(14, np.int64)
    for x in ln: cnt[x] += 1
    off = np.zeros(15, np.int64)
    for i in range(1, 14): off[i+1] = off[i] + cnt[i]
    sym = np.zeros(len(ln), np.int64)
    for s, x in enumerate(ln):
        if x: sym[off[x]] = s; off[x] += 1
    return cnt, sym


@njit(cache=True)
def _blast(src, out, lc, ls, nc, ns, dc, ds):
    base = np.array([3,2,4,5,6,7,8,9,10,12,16,24,40,72,136,264]); extra = np.array([0,0,0,0,0,0,0,0,1,2,3,4,5,6,7,8])
    pos = 0; buf = 0; n = 0; o = 0
    lit = src[0]; dic = src[1]; pos = 2
    def_tab = 0
    while True:
        while n < 1: buf |= int(src[pos]) << n; pos += 1; n += 8
        flag = buf & 1; buf >>= 1; n -= 1
        if flag or lit:
            C, S = (nc, ns) if flag else (lc, ls)
            code = 0; first = 0; idx = 0; l = 1
            while True:
                while n < 1: buf |= int(src[pos]) << n; pos += 1; n += 8
                code |= (buf & 1) ^ 1; buf >>= 1; n -= 1
                if code < first + C[l]: break
                idx += C[l]; first = (first + C[l]) << 1; code <<= 1; l += 1
            sym = S[idx + code - first]
            if not flag: out[o] = sym; o += 1; continue
            e = extra[sym]
            while n < e: buf |= int(src[pos]) << n; pos += 1; n += 8
            length = base[sym] + (buf & ((1 << e) - 1)); buf >>= e; n -= e
            if length == 519: return o
            code = 0; first = 0; idx = 0; l = 1
            while True:
                while n < 1: buf |= int(src[pos]) << n; pos += 1; n += 8
                code |= (buf & 1) ^ 1; buf >>= 1; n -= 1
                if code < first + dc[l]: break
                idx += dc[l]; first = (first + dc[l]) << 1; code <<= 1; l += 1
            e = 2 if length == 2 else dic
            while n < e: buf |= int(src[pos]) << n; pos += 1; n += 8
            dist = (ds[idx + code - first] << e) + (buf & ((1 << e) - 1)) + 1; buf >>= e; n -= e
            if dist > o: return -1
            for _ in range(length): out[o] = out[o - dist]; o += 1
        else:
            while n < 8: buf |= int(src[pos]) << n; pos += 1; n += 8
            out[o] = buf & 255; buf >>= 8; n -= 8; o += 1


def read_dbc(path, columns):
    raw = open(path, "rb").read()
    nrec, hdr, rec = struct.unpack("<IHH", raw[4:12])
    out = np.zeros(nrec*rec + 1024, np.uint8)
    got = _blast(np.frombuffer(raw[hdr+4:], np.uint8), out, *_table(LIT), *_table(LEN), *_table(DIST))
    if not nrec*rec <= got <= nrec*rec + 1: raise ValueError(f"{path}: decoded {got} bytes, expected {nrec*rec}")
    a = out[:nrec*rec].reshape(nrec, rec)
    pos, res = 1, {}
    for i in range(32, hdr - 1, 32):
        f = raw[i:i+32]
        if f[0] == 13: break
        name, w = f[:11].split(b"\0")[0].decode(), f[16]
        if name in columns: res[name] = np.char.strip(np.ascontiguousarray(a[:, pos:pos+w]).view(f"S{w}").ravel().astype(str))
        pos += w
    return pd.DataFrame(res)
