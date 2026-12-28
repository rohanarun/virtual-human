"""Compact binary format for the anatomy meshes shown in the browser.

    gzip( u32 header length | JSON header | position planes | index planes )

Positions are integers on a 0.1 mm grid. Vertices are stored in order of first
use, as zigzag deltas from the previous vertex of the same part. Indices are
stored as (next unused vertex - index), so a vertex seen for the first time is
always 0. Every stream is split into a low-byte and a high-byte plane, which is
what lets gzip do well. The JavaScript decoder is in web/vh-body3d.js, and
web/test_engines.mjs checks that it reproduces this one exactly.
"""

from __future__ import annotations

import gzip
import json
import struct

import numpy as np

GRID_M = 1e-4      # position grid: 0.1 mm


def first_use_order(q, t):
    """Renumber vertices by first appearance in the index list; drop unused ones."""
    flat = t.ravel()
    used, first = np.unique(flat, return_index=True)
    order = used[np.argsort(first)]
    remap = np.empty(len(q), np.int64)
    remap[order] = np.arange(len(order))
    return q[order], remap[t]


def _planes(u):
    if len(u) and (u.min() < 0 or u.max() > 0xFFFF):
        raise ValueError("value does not fit in 16 bits")
    u = u.astype(np.uint16)
    return (u & 0xFF).astype(np.uint8).tobytes() + (u >> 8).astype(np.uint8).tobytes()


def encode(parts, meta) -> bytes:
    """parts: list of (info dict, integer vertices (n,3), triangles (m,3))."""
    infos, pos, idx = [], [], []
    for info, q, t in parts:
        q, t = first_use_order(np.asarray(q, np.int64), np.asarray(t, np.int64))
        d = np.diff(q, axis=0, prepend=np.zeros((1, 3), np.int64))
        pos.append(np.where(d >= 0, 2 * d, -2 * d - 1))
        flat = t.ravel()
        seen = np.maximum.accumulate(flat)
        nxt = np.concatenate([[0], seen[:-1] + 1])
        idx.append(nxt - flat)
        infos.append({**info, "nv": len(q), "nt": len(t)})
    head = json.dumps({**meta, "grid_m": GRID_M, "parts": infos}, separators=(",", ":"), ensure_ascii=False).encode()
    p = np.concatenate(pos)
    body = b"".join(_planes(p[:, a]) for a in range(3)) + _planes(np.concatenate(idx))
    return gzip.compress(struct.pack("<I", len(head)) + head + body, 9, mtime=0)


def decode(blob: bytes):
    """Inverse of encode: (header, [(info, vertices in metres, triangles)])."""
    raw = gzip.decompress(blob)
    n = struct.unpack_from("<I", raw)[0]
    head = json.loads(raw[4:4 + n])
    nv = sum(p["nv"] for p in head["parts"])
    ni = 3 * sum(p["nt"] for p in head["parts"])
    at = 4 + n

    def planes(count):
        nonlocal at
        b = np.frombuffer(raw, np.uint8, 2 * count, at)
        at += 2 * count
        return b[:count].astype(np.int64) | (b[count:].astype(np.int64) << 8)

    z = np.stack([planes(nv) for _ in range(3)], 1)
    d = np.where(z & 1, -((z + 1) >> 1), z >> 1)
    codes = planes(ni)
    out, v0, i0 = [], 0, 0
    for p in head["parts"]:
        v = np.cumsum(d[v0:v0 + p["nv"]], axis=0) * head["grid_m"]
        c = codes[i0:i0 + 3 * p["nt"]]
        # an index is new exactly when its code is 0
        nxt = np.concatenate([[0], np.cumsum(c == 0)[:-1]])
        out.append((p, v, (nxt - c).reshape(-1, 3)))
        v0 += p["nv"]
        i0 += 3 * p["nt"]
    return head, out
